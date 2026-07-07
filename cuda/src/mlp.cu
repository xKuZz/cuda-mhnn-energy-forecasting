#include "mlp.cuh"

__global__ void mlp_sigmoid_activation(float* hidden_output, float* trainable_parameters, int n_one_nn_trainable_parameters, int output_size, int hidden_size, int padded_hidden_size, int n_neural_networks, int n_samples) {
	int index = blockIdx.x * blockDim.x + threadIdx.x;

	if (index < padded_hidden_size * n_samples * n_neural_networks) {
		int my_nn = index / (padded_hidden_size * n_samples);
		int my_hn = (index % (padded_hidden_size * n_samples)) / n_samples;
		if (my_hn < padded_hidden_size) {
			float data = hidden_output[index] + trainable_parameters[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - hidden_size + my_hn];
			hidden_output[index] = 1.0f / (1.0f + expf(-data));
		}
	}

}

__global__ void mlp_padded_to_zero(float* trainable_parameters, int input_size, int padded_input_size, int hidden_size, int padded_hidden_size, int output_size, int n_neural_networks, int n_trainable_parameters) {
	int index = blockIdx.x * blockDim.x + threadIdx.x;

	int output_weights_start = padded_input_size * hidden_size;
	int hidden_bias_start = output_weights_start + padded_hidden_size * output_size;

	if (index < output_weights_start) {
		int my_inp_idx = index % padded_input_size;

		if (my_inp_idx >= input_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if (index < hidden_bias_start) {
		int my_hid_idx = (index- output_weights_start) % padded_hidden_size;
		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}

}

MLP::MLP(int hidden_size, int n_neural_networks, Dataset& data, int seed)
{
	this->data = data;
	// Basic information initialization	
	this->hidden_size = hidden_size;
	this->n_neural_networks = n_neural_networks;

	data.prepareMLP();
	this->lags = data.getLags();
	this->n_features_in = data.getNFeaturesIn();
	this->n_features_out = data.getOutputSize();
	
	this->n_samples = data.getActualNSamples();
	this->padded_n_samples = data.getPaddedNSamples();

	this->padded_input_size = data.getPaddedInputSize();
	this->padded_hidden_size = hidden_size + getPaddingModulo(hidden_size, 8);

	this->d_x = data.get_X();
	this->d_y = data.get_Y();
	this->seed = seed;

	one_nn_trainable_parameters = hidden_size * (padded_input_size + 1) + n_features_out * (padded_hidden_size + 1);
	n_trainable_parameters = n_neural_networks * one_nn_trainable_parameters;

	// Parameter initialization and memory allocation
	CUDA_CALL(cudaMalloc((void**)&d_trainable_parameters, n_trainable_parameters * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness, n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_hidden_output, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_final_output, n_neural_networks * padded_n_samples * n_features_out * sizeof(float)));

	curandGenerator_t gen;
	CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
	CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, seed));
	CURAND_CALL(curandGenerateUniform(gen, d_trainable_parameters, n_trainable_parameters));
	curandShiftInitialization(d_trainable_parameters, n_trainable_parameters);

	// cuBLAS setup
	CUBLAS_CALL(cublasCreate(&mainHandle));
	CUDA_CALL(cudaMalloc((void**)&cublas_Inputs, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_HiddenWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_HiddenOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_FinalOutput, n_neural_networks * sizeof(float*)));

	std::vector<float*> aux(n_neural_networks);

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_x;
	CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_trainable_parameters + i * one_nn_trainable_parameters;
	CUDA_CALL(cudaMemcpy(cublas_HiddenWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] += padded_input_size * hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_OutputWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_hidden_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_HiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	n_blocks = ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / (blockSize*1.0f));
	n_blocks_padding = ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
}

NN* MLP::clone(int new_pop_size)
{
	return new MLP(hidden_size, new_pop_size, data, seed);
}

MLP::~MLP()
{
	/*//std::cout << "Limpiando memoria" << std::endl;
	CUDA_CALL(cudaFree(d_hidden_output));
	CUDA_CALL(cudaFree(cublas_Inputs));
	CUDA_CALL(cudaFree(cublas_HiddenWeights));
	CUDA_CALL(cudaFree(cublas_OutputWeights));
	CUDA_CALL(cudaFree(cublas_HiddenOutput));
	CUDA_CALL(cudaFree(cublas_FinalOutput));
	cublasDestroy(mainHandle);
	*/
}

void MLP::updateFitness()
{
	mlp_padded_to_zero << <n_blocks_padding, blockSize >> > (d_trainable_parameters, n_features_in * lags, padded_input_size, hidden_size, padded_hidden_size, n_features_out, n_neural_networks, one_nn_trainable_parameters);
	putBiasInOutputv2();
	CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, hidden_size, padded_input_size, &alpha, cublas_Inputs, padded_n_samples, cublas_HiddenWeights, padded_input_size, &beta0, cublas_HiddenOutput, padded_n_samples, n_neural_networks));
	mlp_sigmoid_activation << <n_blocks, blockSize >> > (d_hidden_output, d_trainable_parameters, one_nn_trainable_parameters, n_features_out, hidden_size, padded_hidden_size, n_neural_networks, padded_n_samples);
	CUDA_CALL(cudaStreamSynchronize(0));
	CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, n_features_out, padded_hidden_size, &alpha, cublas_HiddenOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta, cublas_FinalOutput, padded_n_samples, n_neural_networks));
	CUDA_CALL(cudaDeviceSynchronize());
	fitness_Compute();
	//saveTrainableParameters("trainableparametersmlp.txt");
	//saveData("hiddenoutputmlp.txt", d_hidden_output, n_neural_networks * padded_n_samples * padded_hidden_size);
	//saveData("finaloutputmlp.txt", d_final_output, n_neural_networks * padded_n_samples * n_features_out);
	//saveData("fitness.txt", d_fitness, n_neural_networks);
}

void MLP::resetIntermediateStructures()
{
	std::vector<float*> aux(n_neural_networks);
	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_x;
	CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	n_blocks = ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / (blockSize * 1.0f));
	n_blocks_padding = ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
	
	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_hidden_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_HiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	
	
}

void MLP::backPropagationGradientDescent(float learning_rate, int n_epochs)
{
	if (d_gradients == 0) {
		CUDA_CALL(cudaMalloc((void**)&d_gradients, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_momentum, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_velocity, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));

		CUDA_CALL(cudaMalloc((void**)&d_hidden_delta_buffer, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMemset(d_hidden_delta_buffer, 0, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));


		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenWeightsGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeightGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenDeltaBuffer, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenBiasGradients, n_neural_networks * sizeof(float*)));
		
		std::vector<float*> aux(n_neural_networks);
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_gradients + i * one_nn_trainable_parameters;
		CUDA_CALL(cudaMemcpy(cublas_HiddenWeightsGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_input_size * hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_OutputWeightGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_hidden_size * n_features_out;
		CUDA_CALL(cudaMemcpy(cublas_HiddenBiasGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));


		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_hidden_delta_buffer + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_HiddenDeltaBuffer, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	
		
	}

	CUDA_CALL(cudaMemset(d_gradients, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMemset(d_adam_velocity, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMemset(d_adam_momentum, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));


	for (int epoch = 0; epoch < n_epochs; ++epoch) {
		// Step 1 - Compute loss in output layer
		computeOutputLayerLoss();

		float new_alpha = 1.0f / n_samples;
		// Step 2 - Compute output weights gradients
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, n_features_out, padded_n_samples, &new_alpha, cublas_HiddenOutput, padded_n_samples, cublas_FinalOutput, padded_n_samples, &beta0, cublas_OutputWeightGradients, padded_hidden_size, n_neural_networks));
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_T, padded_n_samples, padded_hidden_size, n_features_out, &alpha, cublas_FinalOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta0, cublas_HiddenDeltaBuffer, padded_n_samples, n_neural_networks));

	    int my_block_size = get_threads_per_block(n_samples);
		bufferReductionMLPSigmoid << <n_neural_networks * hidden_size, my_block_size, my_block_size * sizeof(float) >> > (d_hidden_delta_buffer, d_hidden_output, d_gradients, n_samples, padded_n_samples, hidden_size, padded_hidden_size, one_nn_trainable_parameters, padded_input_size * hidden_size + padded_hidden_size * n_features_out);

		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_input_size, hidden_size, padded_n_samples, &new_alpha, cublas_Inputs, padded_n_samples, cublas_HiddenDeltaBuffer, padded_n_samples, &beta0, cublas_HiddenWeightsGradients, padded_input_size, n_neural_networks));
		CUDA_CALL(cudaDeviceSynchronize());


		int my_n_blocks = ceil((n_neural_networks * one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
		
		//saveOutput();
		cudaDeviceSynchronize();
		//saveData("gradients.txt", d_gradients, one_nn_trainable_parameters * n_neural_networks);
		float lr = learning_rate * sqrt(1 - pow(beta_2, epoch + 1)) / (1 - pow(beta_1, epoch + 1));
		applyADAM<< <my_n_blocks, blockSize >> > (d_gradients, d_trainable_parameters, d_adam_momentum, d_adam_velocity, lr, one_nn_trainable_parameters, n_neural_networks);
		
		cudaDeviceSynchronize();
		updateFitness();
		cudaDeviceSynchronize();
	}
}

__global__ void bufferReductionMLPSigmoid(float* d_buffer, float* d_hidden_states, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start) {
	extern __shared__ volatile float shared_memory[];

	int tid = threadIdx.x;
	int block_size = blockDim.x;
	int n_block = blockIdx.x;
	int my_feat = n_block % feat_size;
	int my_nn = n_block / feat_size;

	shared_memory[tid] = 0;

	for (int curr_sample = tid; curr_sample < n_samples; curr_sample += block_size) {
		int idx = my_nn * padded_n_samples * padded_feat_size + my_feat * padded_n_samples + curr_sample;
		d_buffer[idx] = d_buffer[idx] * d_hidden_states[idx] * (1 - d_hidden_states[idx]);
		shared_memory[tid] += d_buffer[idx];
	}
	__syncthreads();


	if (block_size >= 1024) { if (tid < 512) { shared_memory[tid] += shared_memory[tid + 512]; } __syncthreads(); }
	if (block_size >= 512) { if (tid < 256) { shared_memory[tid] += shared_memory[tid + 256]; } __syncthreads(); }
	if (block_size >= 256) { if (tid < 128) { shared_memory[tid] += shared_memory[tid + 128]; } __syncthreads(); }
	if (block_size >= 128) { if (tid < 64) { shared_memory[tid] += shared_memory[tid + 64]; } __syncthreads(); }
	if (tid < 32) {
		if (block_size >= 64) shared_memory[tid] += shared_memory[tid + 32];
		shared_memory[tid] += shared_memory[tid + 16];
		shared_memory[tid] += shared_memory[tid + 8];
		shared_memory[tid] += shared_memory[tid + 4];
		shared_memory[tid] += shared_memory[tid + 2];
		shared_memory[tid] += shared_memory[tid + 1];
	}
	if (tid == 0)
		d_output[my_nn * one_nn_trainable_params + my_output_start + my_feat] = shared_memory[0] /n_samples;
}
