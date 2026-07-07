#include "nn.cuh"




template <unsigned int constBlockSize>
__device__ void warpReduce(volatile float* sdata, unsigned int tid) {
    if (constBlockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (constBlockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (constBlockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (constBlockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (constBlockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (constBlockSize >= 2) sdata[tid] += sdata[tid + 1];
}

__device__ void warpReduce(volatile float* sdata, unsigned int tid) {
    if (blockDim.x >= 64) sdata[tid] += sdata[tid + 32];
    if (blockDim.x >= 32) sdata[tid] += sdata[tid + 16];
    if (blockDim.x >= 16) sdata[tid] += sdata[tid + 8];
    if (blockDim.x >= 8) sdata[tid] += sdata[tid + 4];
    if (blockDim.x >= 4) sdata[tid] += sdata[tid + 2];
    if (blockDim.x >= 2) sdata[tid] += sdata[tid + 1];
}

template <unsigned int constBlockSize>
__global__ void fitnessCompute(float* output, float* y, float* fitness, unsigned int nSamples, unsigned int nPaddedSamples, unsigned int output_size) {
    __shared__ volatile float shared_memory[constBlockSize];
    unsigned int tid = threadIdx.x;
    shared_memory[tid] = 0;
    for (int i = tid; i < nPaddedSamples * output_size; i += constBlockSize) {
        int my_sample = i % nPaddedSamples;
        int my_feat = i / nPaddedSamples;
        
        float aux = (my_sample < nSamples) ? output[blockIdx.x * nPaddedSamples * output_size + my_feat * nPaddedSamples + my_sample] - y[my_feat * nSamples + my_sample] : 0;
        shared_memory[tid] += aux * aux / (nSamples * output_size);
    }
    __syncthreads();
    if (constBlockSize >= 1024) { if (tid < 512) { shared_memory[tid] += shared_memory[tid + 512]; } __syncthreads(); }
    if (constBlockSize >= 512) { if (tid < 256) { shared_memory[tid] += shared_memory[tid + 256]; } __syncthreads(); }
    if (constBlockSize >= 256) { if (tid < 128) { shared_memory[tid] += shared_memory[tid + 128]; } __syncthreads(); }
    if (constBlockSize >= 128) { if (tid < 64) { shared_memory[tid] += shared_memory[tid + 64]; } __syncthreads(); }
    if (tid < 32) warpReduce<constBlockSize>(shared_memory, tid);
    if (tid == 0) fitness[blockIdx.x] = shared_memory[0];
}


NN::~NN()
{
    cudaDeviceSynchronize();
    cudaDeviceReset();
}

float* NN::getTrainableParameters()
{
    return d_trainable_parameters;
}

float* NN::getFitness()
{
    return d_fitness;
}

float* NN::getOutputPointer()
{
    return d_final_output;
}

int NN::getOutputStructureSize()
{
    return n_neural_networks * padded_n_samples * n_features_out;
}

int NN::getNNeuralNetworks()
{
    return n_neural_networks;
}


int NN::getOneNNTrainableParameters()
{
    return one_nn_trainable_parameters;
}

void NN::expandFitnessPointer(int additional_size)
{

    CUDA_CALL(cudaFree(d_fitness));
    CUDA_CALL(cudaMalloc((void**)&d_fitness, (additional_size + n_neural_networks) * sizeof(float)));
    std::vector<float> aux(additional_size, std::numeric_limits<float>::infinity());

    CUDA_CALL(cudaMemcpy(d_fitness + n_neural_networks, aux.data(), aux.size() * sizeof(float), cudaMemcpyHostToDevice));

}

void NN::changePartition(float* _d_x, float* _d_y, int _n_samples, int _padded_n_samples)
{
    CUDA_CALL(cudaDeviceSynchronize());
    this->d_x = _d_x;
    this->d_y = _d_y;
    this->n_samples = _n_samples;
    this->padded_n_samples = _padded_n_samples;
}

void NN::saveOutput()
{
    saveData("testx.txt", d_x, padded_n_samples * lags * padded_input_size);
    //saveData("testx.txt", d_x, n_samples * lags* n_features_in);
    saveData("testy.txt", d_y, n_samples * n_features_out);
    saveData("output.txt", d_final_output, n_features_out * padded_n_samples * n_neural_networks);
}

void NN::fitness_Compute()
{
    fitnessCompute<1024> << <n_neural_networks, 1024 >> > (d_final_output, d_y, d_fitness, n_samples, padded_n_samples, n_features_out);
}

void NN::fitness_Compute(cudaStream_t& str)
{
    fitnessCompute<1024> << <n_neural_networks, 1024, 0, str >> > (d_final_output, d_y, d_fitness, n_samples, padded_n_samples, n_features_out);
}

__global__ void bias_to_output(float* bias, float* output, int n_samples, int n_neural_networks, int my_bias_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < my_bias_size * n_neural_networks) {
        int my_neural_network = index / my_bias_size;
        int my_neuron = index % my_bias_size;

        float my_data = bias[index];
        for (int i = 0; i < n_samples; ++i)
            output[my_neural_network * n_samples * my_bias_size + my_neuron * n_samples + i] = my_data;
    }
}
void NN::putBiasInOutput()
{
    int n_blocks = ceil((n_features_out * n_neural_networks * 1.0f) / blockSize);
    bias_to_output<<<n_blocks, blockSize >>> (d_output_bias, d_final_output, padded_n_samples, n_neural_networks, n_features_out);
}

void NN::putBiasInOutput(cudaStream_t& stream)
{
    int n_blocks = ceil((n_features_out * n_neural_networks * 1.0f) / blockSize);
    bias_to_output << <n_blocks, blockSize, 0, stream >> > (d_output_bias, d_final_output, n_samples, n_neural_networks, n_features_out);
}

__global__ void map_range(float* data, int size, float range, float shift) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size)
        data[index] = data[index] * range + shift;

}

__global__ void sigmoid_activation(float* data, int size) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < size)
        data[index] = 1 / (1 + expf(-data[index]));
}

void curandShiftInitialization(float* data, int size, float range, float shift, int blockSize) {
    int my_blocks = ceil(size / blockSize);
    map_range << <my_blocks, blockSize >> > (data, size, range, shift);
}

__global__ void bias_to_output_v2(float* parameters, float* output, int n_one_nn_parameters, int output_size, int n_samples, int padded_n_samples, int n_neural_networks) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < output_size * padded_n_samples) {
        int my_sample = index % padded_n_samples;
        int my_neuron = index / padded_n_samples;

   
        for (int i = 0; i < n_neural_networks; ++i) {
            output[i * padded_n_samples * output_size + my_neuron * padded_n_samples + my_sample] = (my_sample < n_samples) ? parameters[(i + 1) * n_one_nn_parameters - output_size + my_neuron] : 0;
        }
    }
}

void NN::putBiasInOutputv2() {
    int my_blocks = ceil((n_features_out * padded_n_samples * 1.0f) / blockSize);
    bias_to_output_v2 << <my_blocks, blockSize >> > (d_trainable_parameters, d_final_output, one_nn_trainable_parameters, n_features_out, n_samples, padded_n_samples, n_neural_networks);
}

void NN::putBiasInOutputv2(cudaStream_t& stream) {
    int my_blocks = ceil((n_features_out * padded_n_samples * 1.0f) / blockSize);
    bias_to_output_v2 << < my_blocks, blockSize, 0, stream>> > (d_trainable_parameters, d_final_output, one_nn_trainable_parameters, n_features_out, n_samples, padded_n_samples, n_neural_networks);
}

__global__ void compute_output_layer_loss_mse(float* d_final_output, float* d_y, int n_samples, int padded_n_samples, int n_features_out, int n_neural_networks) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    if (id < n_neural_networks * padded_n_samples * n_features_out) {
        int my_sample = id % padded_n_samples;
        int my_feat = (id / padded_n_samples) % n_features_out;
        d_final_output[id] = (my_sample < padded_n_samples) ? (2.0f / n_features_out) * (d_final_output[id]- d_y[my_feat * n_samples + my_sample]) : 0;
    }
}

void NN::computeOutputLayerLoss() {
    int my_n_blocks = ceil((n_features_out * padded_n_samples * n_neural_networks * 1.0f) / (blockSize * 1.0f));
    compute_output_layer_loss_mse<<<my_n_blocks,blockSize>>>(d_final_output, d_y, n_samples, padded_n_samples, n_features_out, n_neural_networks);

    int my_block_size = get_threads_per_block(n_samples);
    bufferReduction<<<n_neural_networks*n_features_out,my_block_size, my_block_size * sizeof(float) >> >(d_final_output, d_gradients, n_samples, padded_n_samples, n_features_out, n_features_out, one_nn_trainable_parameters, one_nn_trainable_parameters - n_features_out);

}

int get_threads_per_block(int n) {
    if (n > 512) return 1024;
    if (n > 256) return 512;
    if (n > 128) return 256;
    if (n > 64) return 128;
    if (n > 32) return 64;
    return 32;
}


__global__ void bufferReduction(float* d_buffer, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start) {
    extern __shared__ volatile float shared_memory[];

    int tid = threadIdx.x;
    int block_size = blockDim.x;
    int n_block = blockIdx.x;
    int my_feat = n_block % feat_size;
    int my_nn = n_block / feat_size;

    shared_memory[tid] = 0;

    for (int curr_sample = tid; curr_sample < n_samples; curr_sample += block_size)
        shared_memory[tid] += d_buffer[my_nn * padded_n_samples * padded_feat_size + my_feat * padded_n_samples + curr_sample]/n_samples;
    __syncthreads();


    if (block_size >= 1024) { if (tid < 512) { shared_memory[tid] += shared_memory[tid + 512]; } __syncthreads(); }
    if (block_size >= 512) { if (tid < 256) { shared_memory[tid] += shared_memory[tid + 256]; } __syncthreads(); }
    if (block_size >= 256) { if (tid < 128) { shared_memory[tid] += shared_memory[tid + 128]; } __syncthreads(); }
    if (block_size >= 128) { if (tid < 64) { shared_memory[tid] += shared_memory[tid + 64]; } __syncthreads(); }
    if (tid < 32) warpReduce(shared_memory, tid);
    if (tid == 0)
        d_output[my_nn * one_nn_trainable_params + my_output_start + my_feat] = shared_memory[0];
}

__global__ void applySGD(float* d_gradients, float* d_trainable_parameters, float learning_rate, int one_nn_trainable_parameter, int n_neural_network) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    if (id < one_nn_trainable_parameter * n_neural_network) {
        d_trainable_parameters[id] -= learning_rate * d_gradients[id];
    }
}

__global__ void applyADAM(float* d_gradients, float* d_trainable_parameters, float* d_momentum, float* d_velocities, float learning_rate, int one_nn_trainable_parameters, int n_neural_network) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    if (id < one_nn_trainable_parameters * n_neural_network) {
        // Gradient clipping
        d_gradients[id] = fmaxf(-10.0, d_gradients[id]);
        d_gradients[id] = fminf(10.0, d_gradients[id]);
        d_momentum[id] = beta_1 * d_momentum[id] + (1.0f-beta_1) * d_gradients[id];
        d_velocities[id] = beta_2 * d_velocities[id] + (1.0f-beta_2) * d_gradients[id] * d_gradients[id];
        d_trainable_parameters[id] -= learning_rate * d_momentum[id] / (sqrtf(d_velocities[id] ) + 1e-8f);
    }
}