import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
import torch.autograd as autograd

import Multi_Trials.helpers.utilities_basic as utb
from Multi_Trials.helpers.model_factory import ModelFactory

import os
import time

import warnings
warnings.filterwarnings('ignore')


class Exp_Main(object):
    def __init__(self, config):
        # model parameters
        self.config = config
        self.nG = config.nGroups
        self.uG = config.useGroups
        self._get_data()
        self.device = self._acquire_device()
        self._build_models()

        # training params
        self.batch_size = config.batch_size
        self.lr = config.lr
        self.epochs = config.epochs
        self.lrswitch = (self.epochs * config.phase_sw).astype(int).tolist()
        self.phase_sw = config.phase_sw

        # WGAN-GP params
        self.disc_steps = config.disc_steps
        self.lambd = config.lambd

        # model optimization
        self.optim_qgen = [optim.Adam(self.quantum_module_list[nq].parameters(), lr=self.lr[0]) for nq in range(self.uG)]
        self.optim_discs = [optim.Adam(self.disc_list[nd].parameters(), lr=self.lr[0]) for nd in range(self.uG)]

        # model scores
        self.loss_disc = [[] for _ in range(self.uG)]    # overall losses
        self.loss_qgen = [[] for _ in range(self.uG)]


    def _get_data(self):
        train_dataset, train_loader, test_dataset, test_loader, df = utb.data_provider(self.config)
        self.train_dataset = train_dataset
        self.train_loader = train_loader
        self.test_dataset = test_dataset
        self.test_loader = test_loader
        self.nGFeats = [train_dataset.data_g[i].shape[1] for i in range(self.config.nGroups)]
        self.config.nGFeats = self.nGFeats
        self.data_df = df

    def _acquire_device(self):
        if self.config.use_gpu:
            device = torch.device("cuda" if torch.cuda.is_available() else "mps"
            if torch.backends.mps.is_available() else "cpu")
            print('Use Device: {}'.format(device))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _build_models(self):
        print('Building models')
        models = ModelFactory(config=self.config)
        self.quantum_module_list = models.quantum_model_list.to(self.device)
        self.disc_list = models.disc_list.to(self.device)

    def _update_lr(self, epoch, newlr=None):
        if newlr is None:
            if epoch == self.lrswitch[0]:   newlr = self.lr[1]
            elif epoch == self.lrswitch[1]: newlr = self.lr[2]
            if epoch == self.lrswitch[0] or epoch == self.lrswitch[1]:
                for ug in range(self.uG):   # use groups
                    self.optim_qgen[ug].param_groups[0]['lr'] = newlr
                    self.optim_discs[ug].param_groups[0]['lr'] = newlr
                print(f'\n\t Learning rate at epoch: {epoch+1} for all optimizers changed to {newlr}')

        else:
            for ug in range(self.uG):  # use groups
                self.optim_qgen[ug].param_groups[0]['lr'] = newlr
                self.optim_discs[ug].param_groups[0]['lr'] = newlr
            print(f'\n\t Learning rate at epoch: {epoch+1} for all optimizers changed to {newlr}')

    def wass_loss(self, scores_real, scores_fake):
        return torch.mean(scores_fake) - torch.mean(scores_real)  # to minimize the WD

    def grad_penalty(self, model, x_real, x_fake):
        alpha = torch.rand(x_real.size(0), 1, device=self.device)
        interp_data = alpha*x_real + (1-alpha)*x_fake
        interp_data.requires_grad_(True)

        scores = model(interp_data)

        # Gradient compute of scores w.r.t. the input
        gradients = autograd.grad(outputs=scores, inputs=interp_data,
                                  grad_outputs=torch.ones(scores.size(), device=self.device),
                                  create_graph=True, retain_graph=True)[0]
        # Gradient penalty compute
        grad_p = ((gradients.norm(2, dim=1) - 1)**2).mean()

        return grad_p

    # function to update a pair of generator and discriminator
    def wgan_pair_update(self, x_real, conditional, model_id=0, update_gen=False):
        # model_id = 0, 1, 2 -> Models A, B, or, C
        # x_real has all group's reals
        # conditional -> noise or generated samples (from other/previous gens)
        generator = self.quantum_module_list[model_id]
        discriminator = self.disc_list[model_id]
        optim_gen = self.optim_qgen[model_id]
        optim_disc = self.optim_discs[model_id]

        # generate x_fake using the
        x_fake = generator(conditional.detach())    # for generator -> gradient flow
        x_fake_4disc = torch.clone(x_fake).detach() # for disc update, no need for gradient flow to generator
        if model_id == 0:
            x_real_ = torch.clone(x_real[0])
            scores_real = discriminator(x_real_)
        # Concatenating the [A|B] for model_id == 1 (B) and pass to discriminator
        elif model_id == 1:
            x_fake_4disc = torch.concatenate((conditional.detach(), x_fake_4disc), dim=1)
            x_real_ = torch.concatenate((x_real[0], x_real[1]), dim=1)
            scores_real = discriminator(x_real_)

        scores_fake = discriminator(x_fake_4disc)

        critic_loss = self.wass_loss(scores_real=scores_real, scores_fake=scores_fake)
        grad_p = self.grad_penalty(model=discriminator, x_real=x_real_, x_fake=x_fake_4disc)
        critic_loss += self.lambd * grad_p

        optim_disc.zero_grad()
        critic_loss.backward()
        optim_disc.step()

        # Generator loss compute and update
        if update_gen:
            # x_fake = generator(conditional)
            if model_id == 1:
                x_fake = torch.concatenate((conditional.detach(), x_fake), dim=1)
            scores_fake = discriminator(x_fake)
            gen_loss = -1*torch.mean(scores_fake)
            optim_gen.zero_grad()
            gen_loss.backward()
            optim_gen.step()

            return gen_loss, critic_loss
        else:
            return torch.tensor([0]), critic_loss

    # Three different training phases - Warmup - Transition - Final implemented separately
    def phases(self, x_real_batch, phase, alpha=0.5, update_gen=False):
        # alpha is the amount of fake generated samples to use in transition phase
        # phase = 'warmup', 'transition', 'final'
        losses_disc = [[] for _ in range(self.uG)]
        losses_qgen = [[] for _ in range(self.uG)]
        for model_id in range(self.uG):
            if model_id == 0:
                noise_conditional = torch.randn((x_real_batch[0].size()), device=self.device, dtype=torch.float32)
            elif model_id == 1:
                if phase == 'warmup': # use real data_A to condition
                    noise_conditional = x_real_batch[0]
                elif phase == 'transition': # transition from real to fake data for data_A
                    noise = torch.randn((x_real_batch[0].size()), device=self.device, dtype=torch.float32)
                    x_fake_batch = self.quantum_module_list[0](noise)
                    mask = (torch.rand(x_fake_batch.shape[0], ) < alpha).unsqueeze(1).expand(-1, x_fake_batch.shape[1]).int().to(self.device)
                    noise_conditional = x_fake_batch * mask + (1 - mask) * x_real_batch[0]
                else:
                    noise = torch.randn((x_real_batch[0].size()), device=self.device)
                    noise_conditional = self.quantum_module_list[0](noise)
                    # noise_conditional = x_fake_batch
                # see we ensured the x_real and conditionals are aligned
            gl, dl = self.wgan_pair_update(x_real_batch, conditional = noise_conditional,
                                           model_id=model_id, update_gen=update_gen)
            losses_disc[model_id].append(dl.item())
            losses_qgen[model_id].append(gl.item())
        return losses_qgen, losses_disc


    def train(self, verbose=True):
        phase = 'warmup'
        alpha = 0.0
        train_steps = len(self.train_loader)
        time_now = time.time()
        for epoch in range(self.epochs):
            iter_count = 0  # to help track time with batches
            ldi = [[0] for _ in range(self.uG)]
            lqg = [[0] for _ in range(self.uG)]    # running losses
            for nb, batches in enumerate(self.train_loader):
                iter_count += 1
                batches = [t.float().to(self.device) for t in batches]
                # setup the phase flag and alpha if needed
                if epoch > self.phase_sw[0]:
                    phase='transition'
                    alpha = np.min([1.0, (epoch - self.phase_sw[0]) / (self.phase_sw[1]-self.phase_sw[0])])
                if epoch > self.phase_sw[1]: phase= 'final'
                lqgen, ldisc = self.phases(x_real_batch=batches, phase=phase, alpha=1.0,
                                             update_gen=np.mod(nb, self.disc_steps)==0)
                for ii in range(self.uG):
                    ldi[ii][0] += ldisc[ii][0]
                    lqg[ii][0] += lqgen[ii][0]
                # print after every/few batches
                if nb%3 == 0 and verbose:
                    print(f'Phase: {phase}, \t'
                          f'Epoch: [{epoch+1}/{self.epochs}] | Batch [{nb+1}/{len(self.train_loader)}] |'
                          f'Loss-Gen 0: {lqgen[0][0]:.4f} | Gen 1: {lqgen[1][0]:.4f} '
                          f'Loss-Disc 0: {ldisc[0][0]:.4f} | Disc 1: {ldisc[1][0]:.4f}')
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.epochs - epoch) * train_steps - nb)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            if not verbose and epoch%3 == 0:
                print(f'Phase: {phase}, \t'
                      f'Epoch: [{epoch + 1}/{self.epochs}] |'
                      f'Loss-Gen 0: {lqg[0][0]:.4f} | Gen 1: {lqg[1][0]:.4f} '
                      f'Loss-Disc 0: {ldi[0][0]:.4f} | Disc 1: {ldi[1][0]:.4f}')
                speed = (time.time() - time_now) / 3
                left_time = speed * (self.epochs - epoch)
                print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                time_now = time.time()


            for ii in range(self.uG):
                self.loss_disc[ii].append(ldi[ii])
                self.loss_qgen[ii].append(lqg[ii])

            # update the learning rates
            self._update_lr(epoch=epoch)

            # saving the checkpoint
            # print(f'Saving checkpoint ...')
            self._save_checkpoint()
        return self.loss_qgen, self.loss_disc

    # setting up a set of functions to save and load exp_main information for later
    def get_state(self):
        # Bundle the important information for later
        return {
            'config': self.config,
            'disc_list_state_dict': [model.state_dict() for model in self.disc_list],
            'quantum_module_list_state_dict': [model.state_dict() for model in self.quantum_module_list],
            'optim_discs_state_dict': [model.state_dict() for model in self.optim_discs],
            'optim_qgen_state_dict': [model.state_dict() for model in self.optim_qgen],
            'loss_qgen': self.loss_qgen,
            'loss_disc': self.loss_disc,
        }

    def load_state(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = os.path.join(self.config.root_path, self.config.checkpoint_path)
        else:
            checkpoint_path = os.path.join(self.config.root_path, checkpoint_path)

        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=self.device)

        self.config = checkpoint['config']
        self._load_state_helper(self.disc_list, checkpoint['disc_list_state_dict'])
        self._load_state_helper(self.quantum_module_list, checkpoint['quantum_module_list_state_dict'])
        self._load_state_helper(self.optim_discs, checkpoint['optim_discs_state_dict'])
        self._load_state_helper(self.optim_qgen, checkpoint['optim_qgen_state_dict'])
        self.loss_qgen = checkpoint['loss_qgen']
        self.loss_disc = checkpoint['loss_disc']

        print('Checkpoint Loaded!!1')

    def _load_state_helper(self, destination, source):
        # both are lists
        for i, ns in enumerate(source):
            destination[i].load_state_dict(ns)

    def _save_checkpoint(self):
        checkpoint_path = os.path.join(self.config.root_path, self.config.checkpoint_path)
        exp_state = self.get_state()
        torch.save(exp_state, checkpoint_path)

    def print_losses(self, reply=False, verbose=True):
        uG = self.uG
        plt.figure(figsize=(10, 5))
        flat_ld_ = []
        flat_lg_ = []
        for ii in range(uG):
            ld = self.loss_disc[ii]
            lg = self.loss_qgen[ii]
            flat_ld = [item for sublist in ld for item in sublist]
            flat_lg = [item for sublist in lg for item in sublist]
            flat_ld_.append(flat_ld)
            flat_lg_.append(flat_lg)
            if verbose:
                plt.plot(flat_ld, label=f'Loss Disc {ii}')
                plt.plot(flat_lg, label=f'Loss QGen {ii}')
        if verbose:
            plt.xlabel('Epochs')
            plt.legend()
        if reply:
            return flat_lg_, flat_ld_

    # generate samples using the trained generators
    def gen_samples(self, num_samples=500):
        # requires a trained and loaded Exp_main instance
        with torch.no_grad():
            noise_conditional = torch.randn((num_samples, self.nGFeats[0]), dtype=torch.float32, device=self.device)
            gen_A = self.quantum_module_list[0](noise_conditional)
            gen_B = self.quantum_module_list[1](gen_A)
            gen_samples = torch.concatenate((gen_A, gen_B), dim=1)
        return gen_samples.detach().cpu().numpy()


