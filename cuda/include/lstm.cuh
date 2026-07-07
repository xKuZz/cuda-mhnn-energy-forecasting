#pragma once
#include "nn.cuh"
class LSTM :
    public NN
{
private:

    // Additional intermediate arrays
    float* d_cell_states;

    float* d_hidden_outputs; // Last hidden output and where it will be writen the
    float* d_curr_x_output; // Stream A X by weights
    float* d_recurrent_outputs; // Stream B: recurrent

    // cuBLAS 
    cudaStream_t mainStream, recurrentStream;
    cublasHandle_t mainHandle, recurrentHandle;

    float** cublas_Inputs;
    float** cublas_LSTMXWeights;
    float** cublas_LSTMRecurrentWeights;
    float** cublas_OutputWeights;

    float** cublas_LastHiddenOutput;
    float** cublas_XOutput;
    float** cublas_RecurrentOutput;
    float** cublas_FinalOutput;

    float* d_rnn_delta_buffer_next;
    float* d_rnn_delta_buffer_prev;

    float* d_gates_delta;
    float* d_gates_delta_2;
   

    float** cublas_OutputWeightGradients;
    float** cublas_RecurrentWeightsGradients;
    float** cublas_HiddenWeightsGradients;
    float** cublas_HiddenBiasGradients;
    float** cublas_RNNDeltaBuffer;
    float** cublas_RNNDeltaBuffer2;

    float** cublas_GatesDelta;
    float** cublas_GatesDelta2;

    float* d_recweights_aux;
    float** cublas_LSTMRecWeights2;
    float* d_lstm_plusdelta;
    float* d_gates_output;
    Dataset data;

public:
    NN* clone(int new_pop_size);
    LSTM(int hidden_size, int n_neural_networks, Dataset& data, int seed);
    void updateFitness();
    void resetIntermediateStructures();
    void backPropagationGradientDescent(float learning_rate, int n_epochs);
};

