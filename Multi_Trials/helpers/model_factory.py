import torch
import torch.nn as nn
import torch.autograd as autograd
import numpy as np
import matplotlib.pyplot as plt
from scipy.odr import Model

plt.ion()

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes, efficient_su2, pauli_two_design, n_local

from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.gradients import ReverseEstimatorGradient


from qiskit_torch_module import QuantumModule
from sympy.physics.units import length


def _encoding_layer_with_scaling(vqc, parameters_encoding, parameters_scaling, num_qubits, depth):
    """ Feature map with multiplicative scaling parameters
        depth means current circuit depth
    """
    for q in range(num_qubits):
        idx = (2 * num_qubits) * depth + 2 * q
        vqc.ry(parameters_scaling[idx] * parameters_encoding[q], q)
        vqc.rz(parameters_scaling[idx+1] * parameters_encoding[q], q)


# Creating specific ansatz circuits
def ansatz(nGFeats, depth=1, type='nLoc', entang='full', datareup=0, use_datareup=True):
    # datareup = 0 -> noise , 1 -> single f(B|A), 2 -> double f(C|A,B)
    # Which model is being created now

    if datareup == 0:
        num_qubits = nGFeats[datareup]
        vqc = QuantumCircuit(num_qubits)
        if use_datareup:    # use data reuploading or not, ablation study
            num_params_encoding, num_params_scaling = num_qubits, 2 * num_qubits * depth
        else:
            num_params_encoding, num_params_scaling = num_qubits, 2 * num_qubits
        params_encoding = ParameterVector('e', length=num_params_encoding)
        params_scaling = ParameterVector('s', length=num_params_scaling)
    elif datareup == 1:
        num_qubits = np.max(nGFeats[:datareup+1]) # to have enough qubits for datareuploading in 2nd model
        vqc = QuantumCircuit(num_qubits)
        num_params_encoding = nGFeats[0]
        if use_datareup:
            num_params_scaling = 2 * nGFeats[0] * depth
        else:
            num_params_scaling = 2 * nGFeats[0]
        params_encoding = ParameterVector('e', length=num_params_encoding)
        params_scaling = ParameterVector('s', length=num_params_scaling)
    elif datareup == 2:
        raise NotImplementedError

    # Applying Hadamard at the circuit opening
    for q in range(num_qubits):
        vqc.h(q)
    vqc.barrier()

    params_var = []
    for nd in range(depth):
        if nd == 0 or use_datareup:
            # input encoding layer, if needed
            if datareup < 2:    # both G(A) and G(B) need |A| qubits at input
                _encoding_layer_with_scaling(vqc, params_encoding, params_scaling,
                                             num_qubits=nGFeats[0], depth=nd)
                vqc.barrier()
            elif datareup == 2:
                raise NotImplementedError
        # create the ansatz circuit itself
        skipfinalrot = True if nd < depth - 1 else False    # final rotation gates only on the final layer
        if type == 'RealAmp':
            cct = real_amplitudes(num_qubits=num_qubits, parameter_prefix=f'v{nd}', reps=1,
                                  entanglement=entang, insert_barriers=True, skip_final_rotation_layer=skipfinalrot)
        elif type == 'EFSU2':
            cct = efficient_su2(num_qubits, reps=1, entanglement=entang, insert_barriers=True,
                                parameter_prefix=f'v{nd}', skip_final_rotation_layer=skipfinalrot)
        elif type == 'Pauli2D':
            cct = pauli_two_design(num_qubits, reps=1, insert_barriers=True, parameter_prefix=f'v{nd}',)
        elif type == 'nLoc':
            cct = n_local(num_qubits, rotation_blocks=["ry", "rz"], entanglement_blocks="cz",
                          entanglement=entang, insert_barriers=True, skip_final_rotation_layer=skipfinalrot,
                          reps=1, parameter_prefix=f'v{nd}')
        params_var.append(list(cct.parameters))
        vqc = vqc.compose(cct, vqc.qubits)
        vqc.barrier()

    params_variational = [item for sublist in params_var for item in sublist]
    return vqc, params_encoding, (params_variational, params_scaling)


class ModelFactory(nn.Module):
    def __init__(self, config):
        super(ModelFactory, self).__init__()

        self.config = config
        self.useGroups = config.useGroups
        self.nGFeats = config.nGFeats  # number of features in each group
        self.num_threads = config.num_threads
        self.useScaleGenOut = config.useScaleGenOut     # scale and bias at Quantum Measurements!

        # Quantum CCT parameters
        self.entang = config.entang
        self.qcct = config.qcct     # type of quantum ansatz
        self.depth = config.depth

        self._build_model()

    def _build_model(self):
        print('Creating Generator Models')
        # vqc.draw(output="mpl", style="clifford")

        self.quantum_model_list = nn.ModuleList()
        for nmod in range(self.useGroups):
            if self.qcct == 'MLP':
                model = HiMLP(nGFeats=self.nGFeats, hlayers=self.config.hmlp_layers, level=nmod)
            else:
                vqc, encoding, (variational, scaling) = ansatz(nGFeats=self.nGFeats, depth=self.depth, type=self.qcct,
                                                       entang=self.entang, datareup=nmod, use_datareup=self.config.use_datareup)
                weights = variational + scaling.params
                print(f'Quantum Model: {nmod} with {len(weights)} variational parameters')

                model = QuantumModule(circuit=vqc, encoding_params=encoding, variational_params=weights,
                                      variational_params_initial=('uniform', {'a': -1.0, 'b': 1.0}),
                                      observables=[SparsePauliOp(i*'I'+'Z' + (vqc.num_qubits-i-1)*'I')   # ensure observables on all qubits
                                      for i in range(self.nGFeats[nmod])], # dont want to use IndividualZ as may not have to measure all qubits
                                      num_threads_forward = self.num_threads,
                                      num_threads_backward = self.num_threads
                                      )
                if self.useScaleGenOut:
                    model = QGenerator(model, self.nGFeats[nmod])
            self.quantum_model_list.append(model)
        print('Generators Created!')
        print('Creating ANN-Discriminator Models')
        self.disc_list = nn.ModuleList()
        for nmod in range(self.useGroups):
            self.disc_list.append(Discriminator(self.config, nG=nmod))
        print('ANN-Discriminators Created!')


# To setup a scale and bias parameter at the output of quantum module measurement
class QGenerator(nn.Module):
    def __init__(self, q_module, out_dim):
        super().__init__()
        self.q_module = q_module
        self.out_dim = out_dim
        self.scale = nn.Parameter(torch.ones(out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, z):
        meas = self.q_module(z)
        out = torch.tanh(self.scale * meas + self.bias)
        return out

# To setup a new MLP based generator to replace VQCs for the ablation
class HiMLP(nn.Module):
    def __init__(self, nGFeats, hlayers, level):
        super().__init__()
        if level == 0:
            self.input_dims = nGFeats[level]
            self.output_dims = self.input_dims
        elif level == 1:
            self.input_dims = np.max(nGFeats[:level]).item()
            self.output_dims = nGFeats[level]
        self.activation = nn.GELU()
        layers = []
        self.nlayers = [self.input_dims] + hlayers + [self.output_dims]
        self.name = f'MLP_Gen_{level}'
        print(f'Creating Hierarchical MLP: {self.name}')

        for i in range(len(self.nlayers)-1):
            layers.append(nn.Linear(self.nlayers[i], self.nlayers[i+1]))
            if i < len(self.nlayers)-2:
                layers.append(self.activation)

        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)



class Discriminator(nn.Module):
    def __init__(self, config, nG=0):
        super(Discriminator, self).__init__()
        self.nLayers = config.nLayers
        self.activation = getattr(nn, config.activation)()
        self.input_dims = np.sum(config.nGFeats[:nG+1]).item()
        self.name = f'Disc_{nG}'
        discdims = [self.input_dims] + self.nLayers
        self.disc_modules = nn.ModuleList([nn.Linear(in_dim, out_dim) for in_dim, out_dim in
                                                 zip(discdims[:-1], discdims[1:])])

        self.xavier_init()

    def xavier_init(self):
        for layer in self.disc_modules:
            if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        for ll, layer in enumerate(self.disc_modules):
            if ll < (len(self.disc_modules) - 1):
                x = self.activation(layer(x))
            else:
                x = layer(x)
        return x

# to test the module in isolation
if __name__ == '__main__':
    import argparse
    dict = {}
    dict['useGroups'] = 2
    dict['useQTM'] = True
    dict['num_threads'] = 3
    dict['entang'] = 'full'
    dict['qcct'] = 'nLoc'  # RealAmp, EFSU2, Pauli2D, nLoc
    dict['depth'] = 2
    dict['nGFeats'] = [4, 3, 7]

    dict['nLayers'] = [256, 32, 1]
    dict['activation'] = 'GELU'

    config = argparse.Namespace(**dict)
    mf = ModelFactory(config)
    print('all worked probably!!!!')