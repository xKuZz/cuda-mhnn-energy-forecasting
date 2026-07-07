#pragma once



#include "nn.cuh"

class Elman :
    public NN
{
private:
    // Additional arrays
    float* d_curr_hidden_output;
    float* d_curr_recurrent_output;
    float* d_per_lag_hidden_output;

    // cuBLAS
    cudaStream_t mainStream, recurrentStream;
    cublasHandle_t mainHandle, recurrentHandle;
 
    float** cublas_Inputs;
    float** cublas_HiddenWeights;
    float** cublas_RecurrentWeights;
    float** cublas_OutputWeights;
    
    float** cublas_LastHiddenOutput;
    float** cublas_HiddenOutput;
    float** cublas_RecurrentOutput;
    float** cublas_FinalOutput;

    float** cublas_PerLagHiddenOutput;

    float** cublas_OutputWeightGradients;
    float** cublas_ContextWeightsGradients;
    float** cublas_HiddenWeightsGradients;
    float** cublas_HiddenBiasGradients;
    float** cublas_RNNDeltaBuffer;
    float** cublas_RNNDeltaBuffer2;

    float* d_rnn_delta_buffer_prev;
    float* d_rnn_delta_buffer_next;
    

    Dataset data;

public:
    
    Elman(int hidden_size, int n_neural_networks, Dataset& data, int seed);
    void resetIntermediateStructures();
    NN* clone(int new_pop_size);
    
    void updateFitness();

    void backPropagationGradientDescent(float learning_rate, int n_epochs);
    ~Elman() {
        CUDA_CALL(cudaFree(d_curr_hidden_output));
        CUDA_CALL(cudaFree(d_curr_recurrent_output));

        CUDA_CALL(cudaFree(cublas_Inputs));
        CUDA_CALL(cudaFree(cublas_HiddenWeights));
        CUDA_CALL(cudaFree(cublas_RecurrentWeights));
        CUDA_CALL(cudaFree(cublas_OutputWeights));

        CUDA_CALL(cudaFree(cublas_LastHiddenOutput));
        CUDA_CALL(cudaFree(cublas_HiddenOutput));
        CUDA_CALL(cudaFree(cublas_RecurrentOutput));
        CUDA_CALL(cudaFree(cublas_FinalOutput));

        CUBLAS_CALL(cublasDestroy(mainHandle));
        CUBLAS_CALL(cublasDestroy(recurrentHandle));
        CUDA_CALL(cudaStreamDestroy(mainStream));
        CUDA_CALL(cudaStreamDestroy(recurrentStream));
    }
};

__global__ void bufferReductionElmanTanh(float* d_buffer, float* d_hidden_states, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start);
