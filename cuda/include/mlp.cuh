#pragma once
#include "nn.cuh"
class MLP :
    public NN
{
private:
    // Additional intermediate arrays
    float* d_hidden_output;

    // CuBLAS
    cublasHandle_t mainHandle;

    float** cublas_Inputs;
    float** cublas_HiddenWeights;
    float** cublas_OutputWeights;
    float** cublas_HiddenOutput;
    float** cublas_FinalOutput;

    Dataset data;

    float** cublas_OutputWeightGradients;
    float** cublas_HiddenWeightsGradients;
    float** cublas_HiddenBiasGradients;

    float* d_hidden_delta_buffer;
    float** cublas_HiddenDeltaBuffer;


public:
    MLP(int hidden_size, int n_neural_networks, Dataset& data, int seed);
    NN* clone(int new_pop_size);
    ~MLP();
    void updateFitness();
    void resetIntermediateStructures();

    void backPropagationGradientDescent(float learning_rate = 0.001, int n_epochs=1);

};

__global__ void bufferReductionMLPSigmoid(float* d_buffer, float* d_hidden_states, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start);
