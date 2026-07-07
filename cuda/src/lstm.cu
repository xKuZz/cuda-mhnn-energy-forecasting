#include "lstm.cuh"

__device__ float sigmoid(float data) {
	return 1.0f / (1.0f + expf(-data));
}

__device__ float dsigmoid(float x) {
	return x * (1 - x);
}

__device__ float dtanh(float x) {
	return 1.0f - x * x;
}


__global__ void lstmCellPointWiseOperations(const float* __restrict__ const x_output, 
	                                        float* __restrict__ rec_output, 
	                                        const float* __restrict__ const tr_params, 
	                                        float* __restrict__ hidden_states, 
	                                        float* __restrict__ cell_candidates,
	                                        int n_one_nn_trainable_parameters, int output_size, int true_hidden_size, int hidden_size, int n_neural_networks, int true_n_samples, int n_samples) {
	
	int index = blockIdx.x * blockDim.x + threadIdx.x;
	int my_nn = index / (hidden_size * n_samples);
	int my_hn = (index / n_samples) % hidden_size;
	int my_sample = index % n_samples;

	if (index < n_neural_networks * n_samples * hidden_size) {
		// Gates
		float input = sigmoid(x_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + my_sample] +
			rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + my_sample] +
			tr_params[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - hidden_size * 4 + my_hn]);

		rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? input : 0;

		float forget = sigmoid(x_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 1 * n_samples + my_sample] +
			rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 1 * n_samples + my_sample] +
			tr_params[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - hidden_size * 3 + my_hn]);

		rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 1 * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? forget : 0;

		float candidate = tanhf(x_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 2 * n_samples + my_sample] +
			rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 2 * n_samples + my_sample] +
			tr_params[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - hidden_size * 2 + my_hn]);

		rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 2 * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? candidate : 0;

		float output = sigmoid(x_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 3 * n_samples + my_sample] +
			rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 3 * n_samples + my_sample] +
			tr_params[(my_nn + 1) * n_one_nn_trainable_parameters - output_size - hidden_size * 1 + my_hn]);

		rec_output[my_nn * hidden_size * 4 * n_samples + my_hn * 4 * n_samples + 3 * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? output : 0;
		// State, cell candidate, hidden output
		float state = forget * cell_candidates[my_nn * hidden_size * n_samples + my_hn * n_samples + my_sample] + input * candidate;
		cell_candidates[my_nn * hidden_size * n_samples + my_hn * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? state : 0;

		hidden_states[my_nn * n_samples * hidden_size + my_hn * n_samples + my_sample] = (my_sample < true_n_samples && my_hn < true_hidden_size) ? output * tanhf(state) : 0;
	}
}

__global__ void lstm_padded_to_zero(float* __restrict__ const trainable_parameters, int input_size, int padded_input_size, int hidden_size, int padded_hidden_size, int output_size, int n_neural_networks, int n_trainable_parameters) {
	int index = blockIdx.x * blockDim.x + threadIdx.x;

	int rec_weights_start = padded_input_size * hidden_size * 4;
	int output_weights_start = rec_weights_start + padded_hidden_size * hidden_size * 4;
	int hidden_bias_start = output_weights_start + output_size * padded_hidden_size;
	int output_bias_start = hidden_bias_start + padded_hidden_size * 4;

	if (index < rec_weights_start) {
		int my_inp_idx = index % padded_input_size;

		if (my_inp_idx >= input_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if (index < output_weights_start) {
		int my_hid_idx = (index - rec_weights_start) % padded_hidden_size;

		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if (index < hidden_bias_start) {
		int my_hid_idx = (index - output_weights_start) % padded_hidden_size;
		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}
	else if (index >= hidden_bias_start + hidden_size && index < output_bias_start) {
		int my_hid_idx = (index - hidden_bias_start) % padded_hidden_size;
		if (my_hid_idx >= hidden_size)
			for (int i = 0; i < n_neural_networks; ++i)
				trainable_parameters[i * n_trainable_parameters + index] = 0;
	}

}

NN* LSTM::clone(int new_pop_size)
{
	return new LSTM(hidden_size, new_pop_size, data, seed);
}

LSTM::LSTM(int hidden_size, int n_neural_networks, Dataset& data, int seed)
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

	
	one_nn_trainable_parameters = padded_hidden_size * hidden_size * 4 + hidden_size * 4 * padded_input_size + padded_hidden_size * 4 + n_features_out * (padded_hidden_size + 1);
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

	CUDA_CALL(cudaMalloc((void**)&d_hidden_outputs, (lags+1) * n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_curr_x_output, n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_recurrent_outputs, (lags+1) * n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_gates_output, (lags) * n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_final_output, n_neural_networks * padded_n_samples * n_features_out * sizeof(float)));

	CUDA_CALL(cudaMemset(d_final_output, 0, n_neural_networks * padded_n_samples * n_features_out * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_cell_states, (lags+1) * n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&cublas_Inputs, n_neural_networks * sizeof(float*)));

	CUDA_CALL(cudaMalloc((void**)&cublas_LSTMXWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_LSTMRecurrentWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeights, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_LastHiddenOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_XOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_RecurrentOutput, n_neural_networks * sizeof(float*)));
	CUDA_CALL(cudaMalloc((void**)&cublas_FinalOutput, n_neural_networks * sizeof(float*)));

	std::vector<float*> aux(n_neural_networks);

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_trainable_parameters + i * one_nn_trainable_parameters;
	CUDA_CALL(cudaMemcpy(cublas_LSTMXWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] += 4 * padded_input_size * hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_LSTMRecurrentWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] += 4 * padded_hidden_size * hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_OutputWeights, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_x_output + i * padded_n_samples * padded_hidden_size * 4;
	CUDA_CALL(cudaMemcpy(cublas_XOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	

	n_blocks_padding = (int)ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
	n_blocks = ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / blockSize);
}

void LSTM::updateFitness()
{
	lstm_padded_to_zero << <n_blocks_padding, blockSize, 0, mainStream >> > (d_trainable_parameters, n_features_in, padded_input_size, hidden_size, padded_hidden_size, n_features_out, n_neural_networks, one_nn_trainable_parameters);
	putBiasInOutputv2(recurrentStream);
	
	CUDA_CALL(cudaMemset(d_cell_states, 0, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMemset(d_hidden_outputs, 0, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float)));
	CUDA_CALL(cudaMemset(d_recurrent_outputs, 0, n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float)));
	std::vector<float*> aux(n_neural_networks);
	
	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_recurrent_outputs + i * padded_n_samples * padded_hidden_size * 4;
	CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));


	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_hidden_outputs + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int j = 0; j < lags; ++j) {

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_x + j * padded_n_samples * padded_input_size;
		CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, hidden_size * 4, padded_input_size, &alpha, cublas_Inputs, padded_n_samples, cublas_LSTMXWeights, padded_input_size, &beta0, cublas_XOutput, padded_n_samples, n_neural_networks));
		//saveData("xoutputlstm.txt", d_curr_x_output, n_neural_networks * n_samples * hidden_size * 4);
		CUBLAS_CALL(cublasSgemmBatched(recurrentHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, hidden_size * 4, padded_hidden_size, &alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_LSTMRecurrentWeights, padded_hidden_size, &beta0, cublas_RecurrentOutput, padded_n_samples, n_neural_networks));
		//saveData("recoutputlstm.txt", d_recurrent_outputs, n_neural_networks * n_samples * hidden_size * 4);
		CUDA_CALL(cudaDeviceSynchronize());

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_recurrent_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size * 4 + i * padded_n_samples * padded_hidden_size * 4;
		CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));


		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_hidden_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		CUDA_CALL(cudaMemcpy(d_recurrent_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size * 4, d_recurrent_outputs + j * n_neural_networks * padded_n_samples * padded_hidden_size * 4, n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float), cudaMemcpyDeviceToDevice));
		CUDA_CALL(cudaMemcpy(d_hidden_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size, d_hidden_outputs + j * n_neural_networks * padded_n_samples * padded_hidden_size, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float), cudaMemcpyDeviceToDevice));
		CUDA_CALL(cudaMemcpy(d_cell_states + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size, d_cell_states + j * n_neural_networks * padded_n_samples * padded_hidden_size, n_neural_networks * padded_n_samples * padded_hidden_size * sizeof(float), cudaMemcpyDeviceToDevice));

		float* d_curr_rec = d_recurrent_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size * 4;
		float* d_last_hout = d_hidden_outputs + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size;
		float* d_cell_cand = d_cell_states + (j + 1) * n_neural_networks * padded_n_samples * padded_hidden_size;

		lstmCellPointWiseOperations << < n_blocks, blockSize >> > (d_curr_x_output, d_curr_rec, d_trainable_parameters, d_last_hout, d_cell_cand, one_nn_trainable_parameters, n_features_out, hidden_size, padded_hidden_size, n_neural_networks, n_samples, padded_n_samples);
		CUDA_CALL(cudaMemcpy(d_gates_output + j * n_neural_networks * padded_n_samples * padded_hidden_size * 4, d_curr_rec, n_neural_networks * padded_n_samples * padded_hidden_size * 4 * sizeof(float), cudaMemcpyDeviceToDevice));
		
	}
	// Una vez se terminen los lags se hace la capa de salida
	CUDA_CALL(cudaDeviceSynchronize());
	CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_N, padded_n_samples, n_features_out, padded_hidden_size, &alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta, cublas_FinalOutput, padded_n_samples, n_neural_networks));
	float* dlast = d_hidden_outputs + lags * n_neural_networks * padded_n_samples * padded_hidden_size;

	// Cómputo del fitness
	fitness_Compute();

	
	//saveTrainableParameters("trainableparameterslstm.txt");
	//saveData("hiddenoutputlstm.txt", d_hidden_outputs, n_neural_networks * padded_n_samples * padded_hidden_size);
	//saveData("finaloutputlstm.txt", d_final_output, n_neural_networks * padded_n_samples * n_features_out);
	//saveData("fitness.txt", d_fitness, n_neural_networks);

}

void LSTM::resetIntermediateStructures()
{
	std::vector<float*> aux(n_neural_networks);
	n_blocks_padding = (int)ceil((one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));
	n_blocks = ceil((padded_hidden_size * padded_n_samples * n_neural_networks * 1.0f) / blockSize);

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_hidden_outputs + i * padded_n_samples * padded_hidden_size;
	CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_curr_x_output + i * padded_n_samples * padded_hidden_size * 4;
	CUDA_CALL(cudaMemcpy(cublas_XOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_recurrent_outputs + i * padded_n_samples * padded_hidden_size * 4;
	CUDA_CALL(cudaMemcpy(cublas_RecurrentOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

	for (int i = 0; i < n_neural_networks; ++i)
		aux[i] = d_final_output + i * padded_n_samples * n_features_out;
	CUDA_CALL(cudaMemcpy(cublas_FinalOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
}

__global__ void compute_gates_delta(float* __restrict__ const d_gates_delta, 
	                                float* __restrict__ const d_gates_delta_2,
	                                const float* __restrict__ const d_gates_outputs,
	                                const float* __restrict__ const d_cell_states,
									const float* __restrict__ const d_prev_cell_states,
	                                const float* __restrict__ const d_rnn_delta,
	                                int n_samples, int padded_n_samples, int hidden_size,  int padded_hidden_size, int n_neural_networks) {

	int index = blockIdx.x * blockDim.x + threadIdx.x;
	

	if (index < padded_n_samples * 4* hidden_size * n_neural_networks) {
		int my_sample = index % padded_n_samples;
		int my_hn = (index / padded_n_samples) % hidden_size;
		int my_part = (index / (padded_n_samples * hidden_size)) % 4;
		int my_nn = index / (padded_n_samples * hidden_size*4);

		
		float part_gate_output = d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + my_part * padded_n_samples + my_sample];
		float cellstate = d_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];

		// We always take the output gate output
		float my_output = d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 3 * padded_n_samples + my_sample];

		// If we are computing the output gate delta we make the derivative and multiple by the RNN delta
		if (my_part == 3) {
			my_output = dsigmoid(my_output) * d_rnn_delta[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample] * tanhf(cellstate);
		}
		else { // Otherwise we multiply by the cell state derivative
			my_output *= dtanh(tanhf(cellstate)) * d_rnn_delta[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];
			// Input Gate
			if (my_part == 0) {
				my_output *= dsigmoid(part_gate_output) * d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 2 * padded_n_samples + my_sample];
			}
			// Forget Gate
			else if (my_part == 1) {
				my_output *= dsigmoid(part_gate_output) * d_prev_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];

			}
			// Candidate Gate
			else if (my_part == 2) {
				my_output *= dtanh(part_gate_output) * d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 0 * padded_n_samples + my_sample];
			}
		}
		
		d_gates_delta[index] = (my_sample < n_samples) ? my_output : 0;
		d_gates_delta_2[my_nn * 4 * hidden_size * padded_n_samples + my_hn * 4 * padded_n_samples + my_part * padded_n_samples + my_sample] = (my_sample < n_samples) ? my_output : 0;
	}
}

__global__ void compute_gates_delta_with_additivedelta(float* __restrict__ const d_gates_delta,
	float* __restrict__ const d_gates_delta_2,
	const float* __restrict__ const d_gates_outputs,
	const float* __restrict__ const d_cell_states,
	const float* __restrict__ const d_prev_cell_states,
	const float* __restrict__ const d_rnn_delta,
	const float* __restrict__ const d_plusdelta,
	int n_samples, int padded_n_samples, int hidden_size, int padded_hidden_size, int n_neural_networks) {

	int index = blockIdx.x * blockDim.x + threadIdx.x;


	if (index < padded_n_samples * 4 * hidden_size * n_neural_networks) {
		int my_sample = index % padded_n_samples;
		int my_hn = (index / padded_n_samples) % hidden_size;
		int my_part = (index / (padded_n_samples * hidden_size)) % 4;
		int my_nn = index / (padded_n_samples * hidden_size * 4);


		float part_gate_output = d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + my_part * padded_n_samples + my_sample];
		float cellstate = d_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];

		// We always take the output gate output
		float my_output = d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 3 * padded_n_samples + my_sample];

		// If we are computing the output gate delta we make the derivative and multiple by the RNN delta
		if (my_part == 3) {
			my_output = dsigmoid(my_output) * d_rnn_delta[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample] * tanhf(cellstate);
		}
		else { // Otherwise we multiply by the cell state derivative
			my_output *= dtanh(tanhf(cellstate)) * d_rnn_delta[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];
			my_output += d_plusdelta[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];
			// Input Gate
			if (my_part == 0) {
				my_output *= dsigmoid(part_gate_output) * d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 2 * padded_n_samples + my_sample];
			}
			// Forget Gate
			else if (my_part == 1) {
				my_output *= dsigmoid(part_gate_output) * d_prev_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample];

			}
			// Candidate Gate
			else if (my_part == 2) {
				my_output *= dtanh(part_gate_output) * d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 0 * padded_n_samples + my_sample];
			}
		}

		d_gates_delta[index] = (my_sample < n_samples) ? my_output : 0;
		d_gates_delta_2[my_nn * 4 * hidden_size * padded_n_samples + my_hn * 4 * padded_n_samples + my_part * padded_n_samples + my_sample] = (my_sample < n_samples) ? my_output : 0;
	}
}



// Each warp will do one of the reductions


__global__ void gate_delta_reduction(const float* __restrict__ const d_deltas,
	                                 float* __restrict__ d_out,
	 								 int hidden_size,
	                                 int padded_hidden_size,
									 int n_samples,
	                                 int padded_n_samples,
	                                 int n_rows_per_nn, int n_neural_networks,
	                                 int one_nn_trainable_parameters,
	                                 int offset) {
	
	int warpId = threadIdx.x / 32;
	int laneId = threadIdx.x % 32;
	
	int warps_per_block = blockDim.x / 32;
	float output = 0.0f;

	
	// a) Map Warp Id to a <NN, 4*Hidden_size> Combo
	int pos = blockIdx.x * warps_per_block + warpId;
	int my_nn = pos / n_rows_per_nn;
	int my_hn4 = pos % n_rows_per_nn;
	int my_hn = my_hn4 % hidden_size;
	int my_gate = my_hn4 / hidden_size;
	

	// b) Stride over all samples
	if (pos < n_rows_per_nn * n_neural_networks) {
		for (int id = laneId; id < n_samples; id += 32) {
			output += d_deltas[pos * padded_n_samples + id] / n_samples;
		}

		// c) Warp based reduction
		for (int i = 16; i >= 1; i /= 2)
			output += __shfl_down_sync(0xffffffff, output, i, 32);

		// d) Put output in bias gradients
		if (laneId == 0) {
			d_out[my_nn * one_nn_trainable_parameters + offset + my_gate * padded_hidden_size + my_hn] += output;
		}
			
	}
}

__global__ void compute_next_rnn_delta(const float* const __restrict__ d_gate_deltas,
	                                   const float* const __restrict__ d_gates_outputs,
	                                   const float* const __restrict__ d_trainable_params,
	                                   const float* const __restrict__ d_cell_states,
                                       float* __restrict__ d_rnn_buffer,
	                                   float* __restrict__ d_plusdelta,
	                                   int hidden_size, int padded_hidden_size, int n_samples, int padded_n_samples,
	                                   int offset, int one_nn_trainable_parameters, int n_neural_networks) {

	int index = blockIdx.x * blockDim.x + threadIdx.x;

	if (index < n_neural_networks * padded_hidden_size * padded_n_samples) {
		int my_sample = index % padded_n_samples;
		int my_hn = (index / padded_n_samples) % padded_hidden_size;

		int my_nn = index / (padded_n_samples * padded_hidden_size);
		float my_delta = 0;
		for (int i = 0; i < hidden_size; ++i) {
			for (int part = 0; part < 4; ++part)
				if (my_hn < hidden_size && my_sample < n_samples)
					my_delta += d_gate_deltas[my_nn * 4 * hidden_size * padded_n_samples + i * 4 * padded_n_samples + part * padded_n_samples + my_sample] *
					            d_trainable_params[my_nn * one_nn_trainable_parameters + offset + i * 4 * padded_hidden_size + part * padded_hidden_size + my_hn];	
		}
		float my_prev = d_rnn_buffer[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample];
		d_rnn_buffer[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample] = my_delta;
		d_plusdelta[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample] += 
			
			(my_sample < n_samples && my_hn < hidden_size) ?
			d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 1 * padded_n_samples + my_sample] *
			d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 3 * padded_n_samples + my_sample] *
			dtanh(tanhf(d_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample])) * my_prev : 0;
			
	}

}

__global__ void compute_remaining_rnn_delta(const float* const __restrict__ d_gate_deltas,
	const float* const __restrict__ d_gates_outputs,
	const float* const __restrict__ d_trainable_params,
	const float* const __restrict__ d_cell_states,
	float* __restrict__ d_rnn_buffer,
	float* __restrict__ d_plusdelta,
	int hidden_size, int padded_hidden_size, int n_samples, int padded_n_samples,
	int offset, int one_nn_trainable_parameters, int n_neural_networks) {

	int index = blockIdx.x * blockDim.x + threadIdx.x;

	if (index < n_neural_networks * padded_hidden_size * padded_n_samples) {
		int my_sample = index % padded_n_samples;
		int my_hn = (index / padded_n_samples) % padded_hidden_size;

		int my_nn = index / (padded_n_samples * padded_hidden_size);
		float my_delta = 0;

		for (int i = 0; i < hidden_size; ++i) {
			for (int part = 0; part < 3; ++part)
				if (my_hn < hidden_size && my_sample < n_samples)
					my_delta += d_gate_deltas[my_nn * 4 * hidden_size * padded_n_samples + i * 4 * padded_n_samples + part * padded_n_samples + my_sample] *
					d_trainable_params[my_nn * one_nn_trainable_parameters + offset + i * 4 * padded_hidden_size + part * padded_hidden_size + my_hn];
		}

		float inside_gates_delta = my_delta;


		for (int i = 0; i < hidden_size; ++i)
			if (my_hn < hidden_size && my_sample < n_samples)
				my_delta += d_gate_deltas[my_nn * 4 * hidden_size * padded_n_samples + i * 4 * padded_n_samples + 3 * padded_n_samples + my_sample] *
				d_trainable_params[my_nn * one_nn_trainable_parameters + offset + i * 4 * padded_hidden_size + 3 * padded_hidden_size + my_hn];

		float my_prev = d_rnn_buffer[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample];
		d_rnn_buffer[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample] = my_delta;

		d_plusdelta[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample] =
			(my_sample < n_samples && my_hn < hidden_size) ?
			(d_plusdelta[my_nn * padded_hidden_size * padded_n_samples + my_hn * padded_n_samples + my_sample] +
			d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 3 * padded_n_samples + my_sample] *
			dtanh(tanhf(d_cell_states[my_nn * padded_n_samples * padded_hidden_size + my_hn * padded_n_samples + my_sample])) * my_prev) *
			d_gates_outputs[my_nn * padded_n_samples * padded_hidden_size * 4 + my_hn * 4 * padded_n_samples + 1 * padded_n_samples + my_sample]: 0;

	}

}


void LSTM::backPropagationGradientDescent(float learning_rate, int n_epochs)
{
	if (d_gradients == 0) {
		CUDA_CALL(cudaMalloc((void**)&d_gradients, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_momentum, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_adam_velocity, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));

		CUDA_CALL(cudaMalloc((void**)&d_rnn_delta_buffer_next, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_rnn_delta_buffer_prev, padded_n_samples * padded_hidden_size * n_neural_networks * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_gates_delta, n_neural_networks * 4 * hidden_size * padded_n_samples * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&d_gates_delta_2, n_neural_networks * 4 * hidden_size * padded_n_samples * sizeof(float)));


		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenWeightsGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_RecurrentWeightsGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_OutputWeightGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_RNNDeltaBuffer, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_RNNDeltaBuffer2, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_HiddenBiasGradients, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_GatesDelta, n_neural_networks * sizeof(float*)));
		CUDA_CALL(cudaMalloc((void**)&cublas_GatesDelta2, n_neural_networks * sizeof(float*)));

		CUDA_CALL(cudaMalloc((void**)&d_recweights_aux, n_neural_networks * hidden_size * hidden_size * 4 * sizeof(float)));
		CUDA_CALL(cudaMalloc((void**)&cublas_LSTMRecWeights2, n_neural_networks * sizeof(float*)));

		CUDA_CALL(cudaMalloc((void**)&d_lstm_plusdelta, n_neural_networks * padded_hidden_size * padded_n_samples * sizeof(float)));
		CUDA_CALL(cudaMemset(d_lstm_plusdelta, 0, n_neural_networks * padded_hidden_size * padded_n_samples * sizeof(float)));

		std::vector<float*> aux(n_neural_networks);

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_recweights_aux + i * hidden_size * hidden_size * 4;
		CUDA_CALL(cudaMemcpy(cublas_LSTMRecWeights2, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_gradients + i * one_nn_trainable_parameters;
		CUDA_CALL(cudaMemcpy(cublas_HiddenWeightsGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_input_size * hidden_size * 4;
		CUDA_CALL(cudaMemcpy(cublas_RecurrentWeightsGradients, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] += padded_hidden_size * hidden_size * 4;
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

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_gates_delta + i * 4 * hidden_size * padded_n_samples;
		CUDA_CALL(cudaMemcpy(cublas_GatesDelta, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_gates_delta_2 + i * 4 * hidden_size * padded_n_samples;
		CUDA_CALL(cudaMemcpy(cublas_GatesDelta2, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
	}

	CUDA_CALL(cudaMemset(d_adam_velocity, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMemset(d_adam_momentum, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));	

	std::vector<float*> aux(n_neural_networks);
	int my_block_size = get_threads_per_block(n_samples);
	for (int epoch = 0; epoch < n_epochs; ++epoch) {
		CUDA_CALL(cudaMemset(d_gradients, 0, one_nn_trainable_parameters * n_neural_networks * sizeof(float)));
		// Step 1 - Compute loss in output layer
		computeOutputLayerLoss();


				float new_alpha = 1.0f / n_samples;
		// Step 2 - Compute output weights gradients

		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_hidden_outputs + (lags) * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
		CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_N, CUBLAS_OP_T, padded_n_samples, padded_hidden_size, n_features_out, &alpha, cublas_FinalOutput, padded_n_samples, cublas_OutputWeights, padded_hidden_size, &beta0, cublas_RNNDeltaBuffer2, padded_n_samples, n_neural_networks));
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, n_features_out, padded_n_samples, &new_alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_FinalOutput, padded_n_samples, &beta0, cublas_OutputWeightGradients, padded_hidden_size, n_neural_networks));
		
		
		// First lag
		// Create data structure for gates deltas
		float* d_prev_lag_hout = d_hidden_outputs + (lags-1)*n_neural_networks * padded_n_samples * padded_hidden_size;
		float* d_lag_hout = d_hidden_outputs + (lags)*n_neural_networks * padded_n_samples * padded_hidden_size;
		float* d_lag_cellstate = d_cell_states + (lags)*n_neural_networks * padded_n_samples * padded_hidden_size;
		float* d_previous_cellstate = d_cell_states + (lags - 1) * n_neural_networks * padded_n_samples * padded_hidden_size;
		float* d_lag_rec_output = d_gates_output + (lags-1)*n_neural_networks * padded_n_samples * padded_hidden_size * 4;
		int n_blocks_deltastruct = ceil((hidden_size * padded_n_samples * n_neural_networks * 4.0f) / blockSize);
		int n_blocks_reduct = ceil((hidden_size * n_neural_networks * 4.0f*32) / my_block_size);

		compute_gates_delta << <n_blocks_deltastruct, blockSize >> > (d_gates_delta, d_gates_delta_2, d_lag_rec_output,d_lag_cellstate, d_previous_cellstate, d_rnn_delta_buffer_next, n_samples, padded_n_samples, hidden_size, padded_hidden_size, n_neural_networks);
		gate_delta_reduction << < n_blocks_reduct, my_block_size >> > (d_gates_delta, d_gradients, hidden_size, padded_hidden_size, n_samples, padded_n_samples, 4 * hidden_size, n_neural_networks, one_nn_trainable_parameters, padded_input_size * hidden_size * 4 + padded_hidden_size * hidden_size * 4 + padded_hidden_size * n_features_out);
	
		// Now we can compute the gradients for the input weights and recurrent weights
		
		for (int i = 0; i < n_neural_networks; ++i)
			aux[i] = d_x + (lags - 1) * padded_n_samples * padded_input_size;
		CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
		
		
		CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_input_size, hidden_size*4, padded_n_samples, &new_alpha, cublas_Inputs, padded_n_samples, cublas_GatesDelta2, padded_n_samples, &beta0, cublas_HiddenWeightsGradients, padded_input_size, n_neural_networks));
		
		if (lags > 1) {
			for (int i = 0; i < n_neural_networks; ++i)
				aux[i] = d_hidden_outputs + (lags-1) * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
			CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
			CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, hidden_size*4, padded_n_samples, &new_alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_GatesDelta2, padded_n_samples, &beta0, cublas_RecurrentWeightsGradients, padded_hidden_size, n_neural_networks));
		}


		int n_blocks_buffer = ceil((n_neural_networks * padded_hidden_size * padded_n_samples * 1.0f) / blockSize);
		for (int current_lag = lags - 2; current_lag >= 0; --current_lag) {
			if (current_lag == lags - 2)
				compute_next_rnn_delta<<<n_blocks_buffer, blockSize>>>(d_gates_delta_2, d_lag_rec_output, d_trainable_parameters, d_lag_cellstate, d_rnn_delta_buffer_next, d_lstm_plusdelta,hidden_size, padded_hidden_size, n_samples, padded_n_samples, padded_input_size* hidden_size * 4, one_nn_trainable_parameters, n_neural_networks);
			else
				compute_remaining_rnn_delta << <n_blocks_buffer, blockSize >> > (d_gates_delta_2, d_lag_rec_output, d_trainable_parameters, d_lag_cellstate, d_rnn_delta_buffer_next, d_lstm_plusdelta, hidden_size, padded_hidden_size, n_samples, padded_n_samples, padded_input_size* hidden_size * 4, one_nn_trainable_parameters, n_neural_networks);

			d_lag_rec_output = d_gates_output + (current_lag) * n_neural_networks * padded_n_samples * padded_hidden_size * 4;
			d_prev_lag_hout = d_hidden_outputs + (current_lag)*n_neural_networks * padded_n_samples * padded_hidden_size;
			d_lag_hout = d_hidden_outputs + (current_lag + 1) * n_neural_networks * padded_n_samples * padded_hidden_size;
			d_lag_cellstate = d_cell_states + (current_lag + 1) * n_neural_networks * padded_n_samples * padded_hidden_size;
			d_previous_cellstate = d_cell_states + (current_lag)*n_neural_networks * padded_n_samples * padded_hidden_size;

			compute_gates_delta_with_additivedelta << <n_blocks_deltastruct, blockSize >> > (d_gates_delta, d_gates_delta_2, d_lag_rec_output, d_lag_cellstate, d_previous_cellstate, d_rnn_delta_buffer_next, d_lstm_plusdelta, n_samples, padded_n_samples, hidden_size, padded_hidden_size, n_neural_networks);
			gate_delta_reduction << < n_blocks_reduct, my_block_size >> > (d_gates_delta, d_gradients, hidden_size, padded_hidden_size, n_samples, padded_n_samples, 4 * hidden_size, n_neural_networks, one_nn_trainable_parameters, padded_input_size* hidden_size * 4 + padded_hidden_size * hidden_size * 4 + padded_hidden_size * n_features_out);

			for (int i = 0; i < n_neural_networks; ++i)
				aux[i] = d_x + (current_lag) * padded_n_samples * padded_input_size;
			CUDA_CALL(cudaMemcpy(cublas_Inputs, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));

			CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_input_size, hidden_size * 4, padded_n_samples, &new_alpha, cublas_Inputs, padded_n_samples, cublas_GatesDelta2, padded_n_samples, &beta, cublas_HiddenWeightsGradients, padded_input_size, n_neural_networks));
		
			if (current_lag > 0) {
				for (int i = 0; i < n_neural_networks; ++i)
					aux[i] = d_hidden_outputs+ (current_lag) * n_neural_networks * padded_n_samples * padded_hidden_size + i * padded_n_samples * padded_hidden_size;
				CUDA_CALL(cudaMemcpy(cublas_LastHiddenOutput, (void*)aux.data(), n_neural_networks * sizeof(float*), cudaMemcpyHostToDevice));
				CUBLAS_CALL(cublasSgemmBatched(mainHandle, CUBLAS_OP_T, CUBLAS_OP_N, padded_hidden_size, hidden_size * 4, padded_n_samples, &new_alpha, cublas_LastHiddenOutput, padded_n_samples, cublas_GatesDelta2, padded_n_samples, &beta, cublas_RecurrentWeightsGradients, padded_hidden_size, n_neural_networks));
			}
		}
		
		int my_n_blocks = ceil((n_neural_networks * one_nn_trainable_parameters * 1.0f) / (blockSize * 1.0f));

		cudaDeviceSynchronize();
		float lr = learning_rate * sqrt(1 - pow(beta_2, epoch + 1)) / (1 - pow(beta_1, epoch + 1));
		applyADAM << <my_n_blocks, blockSize >> > (d_gradients, d_trainable_parameters, d_adam_momentum, d_adam_velocity, lr, one_nn_trainable_parameters, n_neural_networks);

		cudaDeviceSynchronize();
		updateFitness();
		cudaDeviceSynchronize();
	}
}
