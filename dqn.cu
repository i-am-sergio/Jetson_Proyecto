#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <deque>
#include <tuple>
#include <iomanip>
#include <chrono>

// --- UTILIDADES CUDA ---
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error en " << #call << ": " << cudaGetErrorString(err) << \
        " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

__host__ __device__ double relu(double x) {
    return (x > 0) ? x : 0.0;
}

__host__ __device__ double relu_derivative(double x) {
    return (x > 0) ? 1.0 : 0.0;
}

// --- KERNELS CUDA ---
__global__ void forward_hidden_kernel(const double* input, const double* W1, const double* b1,
                                     double* hidden, int input_size, int hidden_size) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (h < hidden_size) {
        double sum = 0.0;
        for (int i = 0; i < input_size; ++i) {
            sum += input[i] * W1[i * hidden_size + h];
        }
        hidden[h] = relu(sum + b1[h]);
    }
}

__global__ void forward_output_kernel(const double* hidden, const double* W2, const double* b2,
                                     double* output, int hidden_size, int output_size) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (o < output_size) {
        double sum = 0.0;
        for (int h = 0; h < hidden_size; ++h) {
            sum += hidden[h] * W2[h * output_size + o];
        }
        output[o] = sum + b2[o];
    }
}

__global__ void compute_output_delta_kernel(const double* output, const double* target,
                                           double* output_delta, int output_size) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (o < output_size) {
        output_delta[o] = output[o] - target[o];
    }
}

__global__ void compute_hidden_delta_kernel(const double* hidden, const double* output_delta,
                                           const double* W2, double* hidden_delta,
                                           int hidden_size, int output_size) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (h < hidden_size) {
        double error = 0.0;
        for (int o = 0; o < output_size; ++o) {
            error += output_delta[o] * W2[h * output_size + o];
        }
        hidden_delta[h] = error * relu_derivative(hidden[h]);
    }
}

__global__ void update_W2_kernel(double* W2, double* b2, const double* hidden,
                                 const double* output_delta, double learning_rate,
                                 int hidden_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = hidden_size * output_size;
    
    if (idx < total_threads) {
        int h = idx / output_size;
        int o = idx % output_size;
        
        W2[h * output_size + o] -= learning_rate * output_delta[o] * hidden[h];
        
        // Solo un thread por output actualiza el bias
        if (h == 0) {
            atomicAdd(&b2[o], -learning_rate * output_delta[o]);
        }
    }
}

__global__ void update_W1_kernel(double* W1, double* b1, const double* input,
                                 const double* hidden_delta, double learning_rate,
                                 int input_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = input_size * hidden_size;
    
    if (idx < total_threads) {
        int i = idx / hidden_size;
        int h = idx % hidden_size;
        
        W1[i * hidden_size + h] -= learning_rate * hidden_delta[h] * input[i];
        
        // Solo un thread por hidden neuron actualiza el bias
        if (i == 0) {
            atomicAdd(&b1[h], -learning_rate * hidden_delta[h]);
        }
    }
}

// --- RED NEURONAL CON CUDA ---
class CudaNeuralNet {
public:
    int input_size, hidden_size, output_size;
    double learning_rate;
    
    // Host (CPU) pointers
    double *h_W1, *h_b1, *h_W2, *h_b2;
    double *h_input, *h_hidden, *h_output;
    double *h_output_delta, *h_hidden_delta;
    
    // Device (GPU) pointers
    double *d_W1, *d_b1, *d_W2, *d_b2;
    double *d_input, *d_hidden, *d_output;
    double *d_output_delta, *d_hidden_delta;
    double *d_target;
    
    CudaNeuralNet(int i_size, int h_size, int o_size, double lr) 
        : input_size(i_size), hidden_size(h_size), output_size(o_size), learning_rate(lr) {
        
        // Allocate host memory
        h_W1 = new double[input_size * hidden_size];
        h_b1 = new double[hidden_size];
        h_W2 = new double[hidden_size * output_size];
        h_b2 = new double[output_size];
        
        h_input = new double[input_size];
        h_hidden = new double[hidden_size];
        h_output = new double[output_size];
        h_output_delta = new double[output_size];
        h_hidden_delta = new double[hidden_size];
        
        // Initialize weights with small random values
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<double> dist(-0.1, 0.1);
        
        for(int i = 0; i < input_size * hidden_size; ++i) h_W1[i] = dist(rng);
        for(int i = 0; i < hidden_size; ++i) h_b1[i] = 0.0;
        for(int i = 0; i < hidden_size * output_size; ++i) h_W2[i] = dist(rng);
        for(int i = 0; i < output_size; ++i) h_b2[i] = 0.0;
        
        // Allocate device memory
        CHECK_CUDA(cudaMalloc(&d_W1, input_size * hidden_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_b1, hidden_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_W2, hidden_size * output_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_b2, output_size * sizeof(double)));
        
        CHECK_CUDA(cudaMalloc(&d_input, input_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_hidden, hidden_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_output, output_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_output_delta, output_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_hidden_delta, hidden_size * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_target, output_size * sizeof(double)));
        
        // Copy initial weights to device
        CHECK_CUDA(cudaMemcpy(d_W1, h_W1, input_size * hidden_size * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b1, h_b1, hidden_size * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_W2, h_W2, hidden_size * output_size * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b2, h_b2, output_size * sizeof(double), cudaMemcpyHostToDevice));
    }
    
    ~CudaNeuralNet() {
        // Free host memory
        delete[] h_W1; delete[] h_b1; delete[] h_W2; delete[] h_b2;
        delete[] h_input; delete[] h_hidden; delete[] h_output;
        delete[] h_output_delta; delete[] h_hidden_delta;
        
        // Free device memory
        CHECK_CUDA(cudaFree(d_W1)); CHECK_CUDA(cudaFree(d_b1));
        CHECK_CUDA(cudaFree(d_W2)); CHECK_CUDA(cudaFree(d_b2));
        CHECK_CUDA(cudaFree(d_input)); CHECK_CUDA(cudaFree(d_hidden));
        CHECK_CUDA(cudaFree(d_output)); CHECK_CUDA(cudaFree(d_output_delta));
        CHECK_CUDA(cudaFree(d_hidden_delta)); CHECK_CUDA(cudaFree(d_target));
    }
    
    std::pair<std::vector<double>, std::vector<double>> forward(const std::vector<double>& input) {
        // Copy input to device
        for(int i = 0; i < input_size; ++i) h_input[i] = input[i];
        CHECK_CUDA(cudaMemcpy(d_input, h_input, input_size * sizeof(double), cudaMemcpyHostToDevice));
        
        // Configure kernel launches
        int block_size = 256;
        
        // Forward to hidden layer
        int grid_size_hidden = (hidden_size + block_size - 1) / block_size;
        forward_hidden_kernel<<<grid_size_hidden, block_size>>>(
            d_input, d_W1, d_b1, d_hidden, input_size, hidden_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Forward to output layer
        int grid_size_output = (output_size + block_size - 1) / block_size;
        forward_output_kernel<<<grid_size_output, block_size>>>(
            d_hidden, d_W2, d_b2, d_output, hidden_size, output_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Copy results back to host
        CHECK_CUDA(cudaMemcpy(h_hidden, d_hidden, hidden_size * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_output, d_output, output_size * sizeof(double), cudaMemcpyDeviceToHost));
        
        std::vector<double> hidden_vec(h_hidden, h_hidden + hidden_size);
        std::vector<double> output_vec(h_output, h_output + output_size);
        
        return {hidden_vec, output_vec};
    }
    
    void train_step(const std::vector<double>& input, const std::vector<double>& target) {
        // Copy input and target to device
        for(int i = 0; i < input_size; ++i) h_input[i] = input[i];
        CHECK_CUDA(cudaMemcpy(d_input, h_input, input_size * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_target, target.data(), output_size * sizeof(double), cudaMemcpyHostToDevice));
        
        // Forward pass
        int block_size = 256;
        
        // Hidden layer forward
        int grid_size_hidden = (hidden_size + block_size - 1) / block_size;
        forward_hidden_kernel<<<grid_size_hidden, block_size>>>(
            d_input, d_W1, d_b1, d_hidden, input_size, hidden_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Output layer forward
        int grid_size_output = (output_size + block_size - 1) / block_size;
        forward_output_kernel<<<grid_size_output, block_size>>>(
            d_hidden, d_W2, d_b2, d_output, hidden_size, output_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Compute output delta
        compute_output_delta_kernel<<<grid_size_output, block_size>>>(
            d_output, d_target, d_output_delta, output_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Compute hidden delta
        compute_hidden_delta_kernel<<<grid_size_hidden, block_size>>>(
            d_hidden, d_output_delta, d_W2, d_hidden_delta, hidden_size, output_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Update weights and biases
        int grid_size_W2 = (hidden_size * output_size + block_size - 1) / block_size;
        update_W2_kernel<<<grid_size_W2, block_size>>>(
            d_W2, d_b2, d_hidden, d_output_delta, learning_rate, hidden_size, output_size);
        CHECK_CUDA(cudaGetLastError());
        
        int grid_size_W1 = (input_size * hidden_size + block_size - 1) / block_size;
        update_W1_kernel<<<grid_size_W1, block_size>>>(
            d_W1, d_b1, d_input, d_hidden_delta, learning_rate, input_size, hidden_size);
        CHECK_CUDA(cudaGetLastError());
        
        // Synchronize
        CHECK_CUDA(cudaDeviceSynchronize());
    }
};

// --- ESTRUCTURAS RESTANTES (sin cambios en lógica) ---
std::mt19937 rng(std::random_device{}());

double random_double(double min, double max) {
    std::uniform_real_distribution<double> dist(min, max);
    return dist(rng);
}

struct Transition {
    std::vector<double> state;
    int action;
    double reward;
    std::vector<double> next_state;
    bool done;
};

// --- AGENTE DQN CON CUDA ---
class CudaDQNAgent {
public:
    CudaNeuralNet nn;
    double gamma = 0.95;
    double epsilon = 1.0;
    double epsilon_min = 0.05;
    double epsilon_decay = 0.9993;
    std::deque<Transition> memory;
    int batch_size = 64;
    int max_memory = 5000;

    CudaDQNAgent(int input, int hidden, int output) 
        : nn(input, hidden, output, 0.005) {}

    int act(const std::vector<double>& state) {
        if (random_double(0, 1) <= epsilon) return (int)random_double(0, nn.output_size - 0.01);
        auto result = nn.forward(state);
        std::vector<double> q_values = result.second;
        return std::distance(q_values.begin(), std::max_element(q_values.begin(), q_values.end()));
    }

    void remember(std::vector<double> s, int a, double r, std::vector<double> ns, bool d) {
        if (memory.size() >= max_memory) memory.pop_front();
        memory.push_back({s, a, r, ns, d});
    }

    void replay() {
        if (memory.size() < batch_size) return;
        std::vector<Transition> batch;
        for(int i=0; i<batch_size; i++) batch.push_back(memory[(int)random_double(0, memory.size()-1)]);

        for (const auto& t : batch) {
            auto fwd = nn.forward(t.state);
            std::vector<double> target = fwd.second;
            double q_update = t.reward;
            if (!t.done) {
                auto next_fwd = nn.forward(t.next_state);
                q_update += gamma * *std::max_element(next_fwd.second.begin(), next_fwd.second.end());
            }
            target[t.action] = q_update;
            nn.train_step(t.state, target);
        }
        if (epsilon > epsilon_min) epsilon *= epsilon_decay;
    }
};

// --- ENTORNO 2D (sin cambios) ---
class GridEnvironment {
    int size;
    int px, py;
    int gx, gy;
    std::vector<std::pair<int, int>> traps;

public:
    GridEnvironment(int n) : size(n) {
        gx = n-1; gy = n-1;
        traps = {{1, 1}, {1, 2}, {3, 2}, {3, 3}, {2, 4}};
    }

    int get_state_size() { return size * size; }
    int get_action_size() { return 4; }

    std::vector<double> reset() {
        px = 0; py = 0;
        return get_encoded_state();
    }

    std::vector<double> get_encoded_state() {
        std::vector<double> state(size * size, 0.0);
        int idx = py * size + px;
        state[idx] = 1.0;
        return state;
    }

    std::pair<double, bool> step(int action) {
        int old_x = px; int old_y = py;

        if (action == 0) py--;
        else if (action == 1) py++;
        else if (action == 2) px--;
        else if (action == 3) px++;

        if (px < 0) px = 0;
        if (px >= size) px = size - 1;
        if (py < 0) py = 0;
        if (py >= size) py = size - 1;

        if (px == old_x && py == old_y) return {-2.0, false};
        if (px == gx && py == gy) return {50.0, true};

        for(auto t : traps) {
            if (px == t.first && py == t.second) return {-50.0, true};
        }

        return {-1.0, false};
    }

    void render() {
        for(int y=0; y<size; ++y) {
            for(int x=0; x<size; ++x) {
                if(x == px && y == py) std::cout << "A ";
                else if(x == gx && y == gy) std::cout << "G ";
                else {
                    bool is_trap = false;
                    for(auto t : traps) if(t.first == x && t.second == y) is_trap = true;
                    if(is_trap) std::cout << "X ";
                    else std::cout << ". ";
                }
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
};

int main() {
    // Mostrar info de GPU
    int deviceCount;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    
    std::cout << "--- EJECUTANDO EN CUDA ---\n";
    std::cout << "GPUs disponibles: " << deviceCount << std::endl;

    std::cout << "\n=== INICIO DQN NORMAL ===\n";
    auto total_start = std::chrono::high_resolution_clock::now();
    
    if (deviceCount > 0) {
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
        std::cout << "Usando GPU: " << prop.name << std::endl;
        std::cout << "Capacidad de computo: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "Memoria global: " << prop.totalGlobalMem / (1024*1024) << " MB\n";
    }
    
    int N = 5;
    GridEnvironment env(N);
    
    CudaDQNAgent agent(env.get_state_size(), 64, env.get_action_size());

    int episodes = 4000;
    
    auto start_time = std::chrono::high_resolution_clock::now();

    std::cout << "\n--- Entrenamiento GridWorld 2D (" << N << "x" << N << ") ---\n";
    std::cout << "A=Agente, G=Meta, X=Trampa\n";

    for (int e = 0; e < episodes; ++e) {
        auto state = env.reset();
        double total_reward = 0;
        bool done = false;
        int steps = 0;

        while (!done && steps < 50) {
            int action = agent.act(state);
            auto res = env.step(action);
            auto next_state = env.get_encoded_state();
            
            agent.remember(state, action, res.first, next_state, res.second);
            agent.replay();

            state = next_state;
            total_reward += res.first;
            done = res.second;
            steps++;
        }

        if ((e + 1) % 100 == 0) {
            auto now = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - total_start);
            std::cout << "Ep: " << std::setw(4) << e + 1 
                    << " | Rwd: " << std::setw(5) << total_reward 
                    << " | Eps: " << std::fixed << std::setprecision(3) << agent.epsilon
                    << " | Tiempo: " << elapsed.count() / 1000.0 << "s"
                    << " | Mem: " << agent.memory.size()
                    << std::endl;
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    
    std::cout << "\nTiempo de entrenamiento: " << duration.count() / 1000.0 << " segundos\n";

    // Al final del entrenamiento (antes de la demostración):
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start);
    std::cout << "\n=== RESUMEN DQN ===\n";
    std::cout << "Tiempo total entrenamiento: " << total_duration.count() / 1000.0 << "s\n";
    std::cout << "Tiempo por episodio: " << total_duration.count() / (double)episodes << "ms\n";
    std::cout << "Epsilon final: " << agent.epsilon << "\n";
    std::cout << "Memoria final: " << agent.memory.size() << " transiciones\n";
    std::cout << "Pasos totales: " << agent.step_count << "\n"; // Necesitarás agregar step_count al agente DQN

    std::cout << "\n--- DEMOSTRACION FINAL ---\n";
    agent.epsilon = 0.0;
    auto state = env.reset();
    bool done = false;
    env.render();
    
    int steps = 0;
    while (!done && steps < 20) {
        int action = agent.act(state);
        auto res = env.step(action);
        
        std::string act_str[] = {"Arriba", "Abajo", "Izquierda", "Derecha"};
        std::cout << "--> " << act_str[action] << "\n";
        
        state = env.get_encoded_state();
        done = res.second;
        env.render();
        steps++;

        if(done && res.first > 0) std::cout << "!!! META ALCANZADA !!!\n";
        if(done && res.first < 0) std::cout << "!!! TRAMPA MORTAL !!!\n";
    }

    return 0;
}