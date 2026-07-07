#include "elman.cuh"



__global__ void elmanHiddenActivation(float* const __restrict__ current_inp_hidden,
	                                  float* const __restrict__ current_recurr_hidden, 
	                                  float* const __restrict__ new_hidden,
	                                  const float* const __restrict__ tr_parameters, 
	                                  int n_one_nn_trainable_parameters, int output_size, 
	                                  int hidden_size, 
	                                  int padded_hidden_size,
	                                  int n_neural_networks, int n_samples, int padded_n_samples)
{
	int index = blockIdx.x * blockDim.x + threadIdx.x;

	if (index < padded_hidden_size * padded_n_samples * n_neural_networks) {
		int my_sample = index % padded_n_samples;
		int my_hn = (index / padded_n_samples) % padded_hidden_size;
		int my_nn = index / (padded_hidden_size * padded_n_samples);
		//int my_nn = index / (padded_hidden_size * n_samples);
		//int my_hn = (index % (hidden_size * n_samples)) / n_samples;

		new_hidden[index] = (my_hn < hidden_size && my_sample < n_samples) ? tanhf(current_inp_hidden[index] + current_recurr_hidden[index] + tr_parameters[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - padded_hidden_size + my_hn]) : 0;
		current_inp_hidden[index] = 0;
		current_recurr_hidden[index] = 0;
	}
}

__global__ void elman_padded_to_zero(float* const __restrict__ trainable_parameters,
	                                 int input_size, int padded_input_size, int hidden_size, 
	                                 int padded_hidden_size, int output_size, int n_neural_networks, int n_trainable_parameters) {
	int index = blockIdx.x * blockDim.x + threadIdx.x;

	int rec_weights_start = padded_input_size * hidden_size;
	int output_weights_start = rec_weights_start + padded_hidden_size * hidden_size;
	int hidden_bias_start = output_weights_start + output_size * padded_hidden_size;
	int output_bias_start = hidden_bias_start + padded_hidden_size;

	if (index < rec_weights_start) {
		int my_inp_idx = index % padded_input_size;

		if (my_inp_idx >= input_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if ( index < output_weights_start) {
		int my_hid_idx = (index - rec_weights_start) % padded_hidden_size;

		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if ( index < hidden_bias_start) {
		int my_hid_idx = (index - output_weights_start) % padded_hidden_size;
		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if (index >= hidden_bias_start + hidden_size && index < output_bias_start)
		for (int i = 0; i < n_neural_networks; ++i)
			trainable_parameters[i * n_trainable_parameters + index] = 0;

}


Elman::Elman(int hidden_size, int n_neural_networks, Dataset& data, int seed)
{
	this->hidden_size = hidden_size;
	this->n_neural_networks = n_neural_networks;
	
	data.prepareRecurrent();
	this->data = data;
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


	one_nn_trainable_parameters = padded_hidden_size * hidden_size + hidden_size * padded_input_size + padded_hidden_size + n_features_out * (padded_hidden_size + 1);
	n_trainable_parameters = n_neural_networks * one_nn_trainable_parameters;
	CUDA_CALL(cudaMalloc((void**)&d_trainable_parameters, n_trainable_parameters * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness, n_neural_networks * sizeof(float)));

	curandGenerator_t gen;
	CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
	CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, seed));
	CURAND_CALL(curandGenerateUniform(gen, d_trainable_parameters, n_trainable_parameters));
	curandShiftInitialization(d_trainable_parameters, n_trainable_parameters);

	CUDA_CALL(cudaStreamCreate(&mainStream));
	CUDA_CALL(cudaStreamCreate(&recurrentStream));

	CUBLAS_CALL(cublasCreate(&mainHandle));
	CUBLAS_CALL(cublasSetStream(mainHandle, mainStream));

	CUBLAS_CALL(cublasCreate(&recurrentHandle));
	CUBLAS_CALL(cublasSetStream(recurrentHandle, recurrentStream));

	CUDA_CALL(cudaMalloc((void**)&d_curr_hidden_output, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_curr_recurrent_output, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_final_output, n_neural_networks * padded_n_samples * n_features_out * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_per_lag_hidden_output, n_neural_networks * padded_n_samples * padded_hidden_size * (lags + 1) * sizeof(float)));
	

	CUDA_CALL(cudaMalloc((void**)&cublas_Inputs, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_HiddenWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_RecurrentWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeights, n_neural_networks * sizeof(float*)));
	
	CUDA_CALL(cudaMalloc((void**)&cublas_LastHiddenOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_HiddenOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_RecurrentOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_FinalOutput, n_neural_networks * sizeof(float*)));
	
	std::vector<float*> aux(n_neural_networks);

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_trainable_parameters + i * one_nn_trainable_parameters;
	CUDA_CALL(cudaMemcpy(cublas_HiddenWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] += padded_input_size * hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_RecurrentWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] += padded_hidden_size * hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_OutputWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_hidden_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_HiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_recurrent_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	n_blocks = (int) ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / blockSize);
	n_blocks_padding = (int) ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
}

void Elman::resetIntermediateStructures()
{
	std::vector<float*> aux(n_neural_networks);
	n_blocks = ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / (blockSize * 1.0f));
	n_blocks_padding = ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_hidden_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_HiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_recurrent_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
}

NN* Elman::clone(int new_pop_size)
{
	return new Elman(hidden_size, new_pop_size, data, seed);
}

void Elman::updateFitness()
{
	elman_padded_to_zero << <n_blocks_padding, blockSize, 0, mainStream >> > (d_trainable_parameters, n_features_in, padded_input_size, hidden_size, padded_hidden_size, n_features_out, n_neural_networks, one_nn_trainable_parameters);
	CUDA_CALL(cudaDeviceSynchronize());
	putBiasInOutputv2(recurrentStream);
	cudaMemsetAsync(d_per_lag_hidden_output, 0, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float), recurrentStream);
	std::vector<float*> aux(n_neural_networks);
	
	int j = 0;
	float* d_last_hidden_output;
	for (j =  0; j < lags; ++j) {
		CUDA_CALL(cudaDeviceSynchronize());

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_x + j * padded_n_samples * padded_input_size;
		CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_per_lag_hidden_output + j * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));


		// Multiplicamos los inputs por los pesos de entrada para sacar currentHiddenOutputs
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, hidden_size, padded_input_size, &alpha, cublas_Inputs, padded_n_samples, cublas_HiddenWeights, padded_input_size, &beta0, cublas_HiddenOutput, padded_n_samples, n_neural_networks));
		CUDA_CALL(cudaDeviceSynchronize());
		CUDA_CALL(cudaStreamSynchronize(recurrentStream));
		// Multiplicamos los lasHiddenOutputs por los pesos recurrentes para sacar currentRecurrentOutput
		CUBLAS_CALL(cublasSgemmBatched(recurrentHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, hidden_size, padded_hidden_size, &alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_RecurrentWeights, padded_hidden_size, &beta0, cublas_RecurrentOutput, padded_n_samples, n_neural_networks));
		

		CUDA_CALL(cudaDeviceSynchronize());
		d_last_hidden_output = d_per_lag_hidden_output + (j+1) * n_neural_networks * padded_n_samples * padded_hidden_size;
		// Sacamos el hidden_output_final y lo ponemos como lastHidenOutput y el resto se queda a 0
		elmanHiddenActivation << <n_blocks, blockSize >> > (d_curr_hidden_output, d_curr_recurrent_output, d_last_hidden_output, d_trainable_parameters, one_nn_trainable_parameters, n_features_out, hidden_size, padded_hidden_size, n_neural_networks, n_samples, padded_n_samples);
		
		CUDA_CALL(cudaDeviceSynchronize());
	}
	
	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_last_hidden_output + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	//saveData("perlagoutputs.txt", d_per_lag_hidden_output, n_neural_networks * (lags + 1) * padded_hidden_size * padded_n_samples);
	// Una vez se terminen los lags se hace la capa de salida
	CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, n_features_out, padded_hidden_size, &alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta, cublas_FinalOutput, padded_n_samples, n_neural_networks));
	
	// Cómputo del fitness
	fitness_Compute();
	
	

}

void Elman::backPropagationGradientDescent(float learning_rate, int n_epochs)
{
	if (d_gradients == 0) {
		CUDA_CALL(cudaMalloc((void**)&d_gradients, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_momentum, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_velocity, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));

		CUDA_CALL(cudaMalloc((void**)&d_rnn_delta_buffer_next, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_rnn_delta_buffer_prev, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));
		//CUDA_CALL(cudaMemset(d_rnn_delta_buffer, 0, lags * padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));


		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenWeightsGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_ContextWeightsGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeightGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_RNNDeltaBuffer, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_RNNDeltaBuffer2, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenBiasGradients, n_neural_networks * sizeof(float*)));

		std::vector<float*> aux(n_neural_networks);
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_gradients + i * one_nn_trainable_parameters;
		CUDA_CALL(cudaMemcpy(cublas_HiddenWeightsGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_input_size * hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_ContextWeightsGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_hidden_size * hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_OutputWeightGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_hidden_size * n_features_out;
		CUDA_CALL(cudaMemcpy(cublas_HiddenBiasGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_rnn_delta_buffer_next + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_RNNDeltaBuffer2, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_rnn_delta_buffer_prev + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_RNNDeltaBuffer, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	}

	CUDA_CALL(cudaMemset(d_adam_velocity, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMemset(d_adam_momentum, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));

	int my_block_size = get_threads_per_block(n_samples);
	for (int epoch = 0; epoch < n_epochs; ++epoch) {
		CUDA_CALL(cudaMemset(d_gradients, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		// Step 1 - Compute loss in output layer
		computeOutputLayerLoss();

		float new_alpha = 1.0f / n_samples;
		// Step 2 - Compute output weights gradients

		std::vector<float*> aux(n_neural_networks);
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_per_lag_hidden_output + lags * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, n_features_out, padded_n_samples, &new_alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_FinalOutput, padded_n_samples, &beta0, cublas_OutputWeightGradients, padded_hidden_size, n_neural_networks));
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_T, padded_n_samples, padded_hidden_size, n_features_out, &alpha, cublas_FinalOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta0, cublas_RNNDeltaBuffer2, padded_n_samples, n_neural_networks));
		
		// ACTIVATION DIFF 1
		float* d_out = d_per_lag_hidden_output + (lags) * n_neural_networks * padded_n_samples * padded_hidden_size;
		bufferReductionElmanTanh << <n_neural_networks * hidden_size, my_block_size, my_block_size * sizeof(float) >> > (d_rnn_delta_buffer_next, d_out, d_gradients, n_samples, padded_n_samples, hidden_size, padded_hidden_size, one_nn_trainable_parameters, padded_input_size * hidden_size + padded_hidden_size*hidden_size + padded_hidden_size * n_features_out);
		
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_x + (lags - 1) * padded_n_samples * padded_input_size;
		CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_input_size, hidden_size, padded_n_samples, &new_alpha, cublas_Inputs, padded_n_samples, cublas_RNNDeltaBuffer2, padded_n_samples, &beta0, cublas_HiddenWeightsGradients, padded_input_size, n_neural_networks));
		
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_per_lag_hidden_output + (lags-1)* n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
		
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, hidden_size, padded_n_samples, &new_alpha, cublas_RecurrentOutput, padded_n_samples, cublas_RNNDeltaBuffer2, padded_n_samples, &beta0, cublas_ContextWeightsGradients, padded_hidden_size, n_neural_networks));

		for (int current_lag = lags - 2; current_lag >= 0; --current_lag) {
			
			CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_T, padded_n_samples, padded_hidden_size, padded_hidden_size, &alpha, cublas_RNNDeltaBuffer2, padded_n_samples, cublas_RecurrentWeights, padded_hidden_size, &beta0, cublas_RNNDeltaBuffer, padded_n_samples, n_neural_networks));
			// ACTIVATION DIFF 2
			d_out = d_per_lag_hidden_output + (current_lag+1)*n_neural_networks * padded_n_samples * padded_hidden_size;

			bufferReductionElmanTanh << <n_neural_networks * hidden_size, my_block_size, my_block_size * sizeof(float) >> > (d_rnn_delta_buffer_prev, d_out, d_gradients, n_samples, padded_n_samples, hidden_size, padded_hidden_size, one_nn_trainable_parameters, padded_input_size * hidden_size + padded_hidden_size * hidden_size + padded_hidden_size * n_features_out);
			
			for (int i = 0; i < n_neural_networks; ++i)
				aux[i] = d_x + (current_lag) * padded_n_samples * padded_input_size;
			CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
			CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_input_size, hidden_size, padded_n_samples, &new_alpha, cublas_Inputs, padded_n_samples, cublas_RNNDeltaBuffer, padded_n_samples, &beta, cublas_HiddenWeightsGradients, padded_input_size, n_neural_networks));

			if (current_lag > 0) {
				for (int i = 0; i < n_neural_networks; ++i)
					aux[i] = d_per_lag_hidden_output + (current_lag)*n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
				CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
				CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, hidden_size, padded_n_samples, &new_alpha, cublas_RecurrentOutput, padded_n_samples, cublas_RNNDeltaBuffer, padded_n_samples, &beta, cublas_ContextWeightsGradients, padded_hidden_size, n_neural_networks));
				CUDA_CALL(cudaMemcpy((void*) d_rnn_delta_buffer_next, (void*) d_rnn_delta_buffer_prev, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float), cudaMemcpyDeviceToDevice));
			}
		}
		int my_block_size = get_threads_per_block(n_samples);
		int my_n_blocks = ceil((n_neural_networks * one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));

		//saveOutput();
		cudaDeviceSynchronize();
		float lr = learning_rate * sqrt(1 - pow(beta_2, epoch + 1)) / (1 - pow(beta_1, epoch + 1));
		//("gradients.txt", d_gradients, one_nn_trainable_parameters* n_neural_networks);
		applyADAM << <my_n_blocks, blockSize >> > (d_gradients, d_trainable_parameters, d_adam_momentum, d_adam_velocity, lr, one_nn_trainable_parameters, n_neural_networks);

		cudaDeviceSynchronize();
		updateFitness();
		cudaDeviceSynchronize();
	}

}

__global__ void bufferReductionElmanTanh(float* d_buffer, float* d_hidden_states, float* d_output, int n_samples, int padded_n_samples, int feat_size, int padded_feat_size, int one_nn_trainable_params, int my_output_start) {
	extern __shared__ volatile float shared_memory[];

	int tid = threadIdx.x;
	int block_size = blockDim.x;
	int n_block = blockIdx.x;
	int my_feat = n_block % feat_size;
	int my_nn = n_block / feat_size;

	shared_memory[tid] = 0;

	for (int curr_sample = tid; curr_sample < n_samples; curr_sample += block_size) {
		int idx = my_nn * padded_n_samples * padded_feat_size + my_feat * padded_n_samples + curr_sample;
		float aux = d_hidden_states[idx] * d_hidden_states[idx];
		aux = (1.0f - aux) / n_samples;
		d_buffer[idx] = aux;
		shared_memory[tid] += aux;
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
	if (tid == 0) {
		d_output[my_nn * one_nn_trainable_params + my_output_start + my_feat] += shared_memory[0];
	}
}