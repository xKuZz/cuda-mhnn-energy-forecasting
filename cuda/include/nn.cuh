#pragma once
#include "cublas_v2.h"
#include "curand.h"
#include "dataset.cuh"
#include <stdio.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <random>

#define CUDA_CALL(x) do { if((x)!=cudaSuccess) { \
    printf("Error %s at %s:%d\n",cudaGetErrorString(cudaGetLastError()), __FILE__, __LINE__);\
    exit(0);}} while(0)

#define CURAND_CALL(x) do { if((x)!=CURAND_STATUS_SUCCESS) { \
    printf("Error at %s:%d\n",__FILE__,__LINE__);\
    exit(0);}} while(0)

#define CUBLAS_CALL(x) do { if((x)!=CUBLAS_STATUS_SUCCESS) { \
    printf("Error at %s:%d\n",__FILE__,__LINE__);\
    exit(0);}} while(0)

constexpr float beta_1 = 0.9;
constexpr float beta_2 = 0.999;
constexpr float epsilon = 10e-8;

// Common GPU-side interface shared by all neural architectures. Metaheuristics
// interact with models through this abstraction without depending on each
// architecture's internal parameter layout.
class NN
{
public:
    virtual ~NN();
protected:
    
    
	float* d_trainable_parameters;
	float* d_fitness;
    float* d_output_bias;
    float* d_output_weights;
    int n_trainable_parameters;
    int one_nn_trainable_parameters;
    int lags;
    int n_features_in;
    int n_features_out;
    int padded_input_size;
    int padded_hidden_size;
    int n_neural_networks;
    int n_samples;
    int padded_n_samples;
    int n_blocks_padding;
    int n_blocks;
    int blockSize = 1024;
    int hidden_size;
    int seed;
    int best_pos;
    

    float alpha = 1.0;
    float beta = 1.0;
    float beta0 = 0.0;

    // Device buffers for inputs, targets, outputs and optional gradient state.
    float* d_x;
    float* d_y;
    float* d_final_output;
    float* d_gradients = 0;
    float* d_adam_momentum = 0;
    float* d_adam_velocity = 0;

public:
    NN() {

    }
    virtual void resetIntermediateStructures() = 0;
    virtual NN* clone(int new_pop_size) = 0;
	float* getTrainableParameters();
	float* getFitness();
    float* getOutputPointer();
   int getOutputStructureSize();
    virtual void updateFitness() = 0;
    int getNNeuralNetworks();
    int getOneNNTrainableParameters();
    void expandFitnessPointer(int additional_size);
    void changePartition(float* _d_x, float* _d_y, int _n_samples, int _padded_n_samples);
    void saveOutput();

    int getPaddingModulo(int my_int, int my_modulo) {
        int mod = my_int % my_modulo;
        return (mod == 0) ? 0 : my_modulo - mod;
    }

    void saveTrainableParameters(const std::string& path) {
        float* h_trainable_parameters = (float*)malloc(n_trainable_parameters * sizeof(float));
        CUDA_CALL(cudaMemcpy(h_trainable_parameters, d_trainable_parameters, n_trainable_parameters * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream file(path);
        for (int i = 0; i < n_trainable_parameters; ++i)
            if (i != n_trainable_parameters - 1)
                file << h_trainable_parameters[i] << " ";
            else
                file << h_trainable_parameters[i];
        free(h_trainable_parameters);
    }

    
    void saveData(const std::string& path, const float* const d_data, int size) {
        float* data = (float*)malloc(size * sizeof(float));
        CUDA_CALL(cudaMemcpy(data, d_data, size * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream file(path);
        for (int i = 0; i < size; ++i)
            if (i != size - 1)
                file << data[i] << " ";
            else
                file << data[i];
    }

    void saveData(const std::string& path, const int* const d_data, int size) {
        int* data = (int*)malloc(size * sizeof(int));
        CUDA_CALL(cudaMemcpy(data, d_data, size * sizeof(int), cudaMemcpyDeviceToHost));
        std::ofstream file(path);
        for (int i = 0; i < size; ++i)
            if (i != size - 1)
                file << data[i] << " ";
            else
                file << data[i];
    }

    void fitness_Compute();
    void fitness_Compute(cudaStream_t& str);
    float returnBestFitness() {
        // Store the best individual position so the same candidate can be
        // reused after the test-partition fitness is recomputed.
        float* data = (float*)malloc(n_neural_networks * sizeof(float));
        CUDA_CALL(cudaMemcpy(data, d_fitness, n_neural_networks * sizeof(float), cudaMemcpyDeviceToHost));
        best_pos = -1;
        float min = std::numeric_limits<float>::max();

        for (int i = 0; i < n_neural_networks; ++i)
        {
            if (!std::isnan(data[i]) && data[i] < min)
            {
                min = data[i];
                best_pos = i;
            }
        }
        

        if (std::isnan(min)) {
            min = data[0];
            best_pos = 0;
        }

        free(data);
        return min;
        
    }

    float returnBestFitnessByPos() {
        float* data = (float*)malloc(n_neural_networks * sizeof(float));
        CUDA_CALL(cudaMemcpy(data, d_fitness, n_neural_networks * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaDeviceSynchronize());
        float output = data[best_pos];
        free(data);
        return output;

    }

    void dumpFinalOutputToFile(const char* file_name ) {
        // Dump only the best individual's predictions. External scripts read
        // these binary files to compute RMSE, MAE and NRMSE.
        float* data = (float*)malloc(padded_n_samples * n_features_out * sizeof(float));
        CUDA_CALL(cudaMemcpy(data, d_final_output + best_pos * padded_n_samples * n_features_out, padded_n_samples * n_features_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaDeviceSynchronize());

        FILE* out = fopen(file_name, "wb");

        if (out != NULL)
        {
            fwrite(data, padded_n_samples * n_features_out * sizeof(float), 1, out);
            fclose(out);
        }
        free(data);
    }

    void putBiasInOutput();
    void putBiasInOutput(cudaStream_t& str);

    void putBiasInOutputv2();
    void putBiasInOutputv2(cudaStream_t& str);

    void computeOutputLayerLoss();
    virtual void backPropagationGradientDescent(float learning_rate=0.001, int n_epochs=1) = 0;
};



__global__ void bias_to_output(float* bias, float* output, int n_samples, int n_neural_networks, int my_bias_size);
template <unsigned int constBlockSize>
__device__ void warpReduce(volatile float* sdata, unsigned int tid);

__device__ void warpReduce(volatile float* sdata, unsigned int tid);

template <unsigned int constBlockSize>
__global__ void fitnessCompute(float* output, float* y, float* fitness, unsigned int nSamples, unsigned int output_size);
void curandShiftInitialization(float* data, int size, float range = 2, float shift = -1, int blockSize = 1024);

template<int constBlockSize>
__global__ void compute_output_layer_loss_mse_shared_mem(float* d_gradients, float* d_output, float* d_y, int n_samples, int padded_n_samples, int output_size, int one_nn_trainable_parameters);


__global__ void bufferReduction(float* d_buffer, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start);
int get_threads_per_block(int n);

__global__ void applySGD(float* d_gradients, float* d_trainable_parameters, float learning_rate, int one_nn_trainable_parameter, int n_neural_network);
__global__ void applyADAM(float* d_gradients, float* d_trainable_parameters, float* d_momentum, float* d_velocities, float learning_rate, int one_nn_trainable_parameters, int n_neural_network);

