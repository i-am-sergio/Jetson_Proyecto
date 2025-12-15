#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <deque>
#include <tuple>
#include <iomanip>

// --- UTILIDADES ---
std::mt19937 rng(std::random_device{}());

double random_double(double min, double max) {
    std::uniform_real_distribution<double> dist(min, max);
    return dist(rng);
}

// --- RED NEURONAL SIMPLE (Sin cambios en lógica, solo se adapta por tamaño) ---
class SimpleNeuralNet {
public:
    int input_size, hidden_size, output_size;
    double learning_rate;
    std::vector<std::vector<double>> W1, W2;
    std::vector<double> b1, b2;

    SimpleNeuralNet(int i_size, int h_size, int o_size, double lr) 
        : input_size(i_size), hidden_size(h_size), output_size(o_size), learning_rate(lr) {
        
        W1.resize(input_size, std::vector<double>(hidden_size));
        b1.resize(hidden_size, 0.0);
        W2.resize(hidden_size, std::vector<double>(output_size));
        b2.resize(output_size, 0.0);

        // Inicialización de pesos pequeños
        for(auto& row : W1) for(auto& w : row) w = random_double(-0.1, 0.1);
        for(auto& row : W2) for(auto& w : row) w = random_double(-0.1, 0.1);
    }

    std::pair<std::vector<double>, std::vector<double>> forward(const std::vector<double>& input) {
        std::vector<double> hidden(hidden_size, 0.0);
        std::vector<double> output(output_size, 0.0);

        for (int h = 0; h < hidden_size; ++h) {
            for (int i = 0; i < input_size; ++i) hidden[h] += input[i] * W1[i][h];
            hidden[h] += b1[h];
            if (hidden[h] < 0) hidden[h] = 0; // ReLU
        }

        for (int o = 0; o < output_size; ++o) {
            for (int h = 0; h < hidden_size; ++h) output[o] += hidden[h] * W2[h][o];
            output[o] += b2[o];
        }
        return {hidden, output};
    }

    void train_step(const std::vector<double>& input, const std::vector<double>& target) {
        auto [hidden, output] = forward(input);
        std::vector<double> output_delta(output_size);
        for (int o = 0; o < output_size; ++o) output_delta[o] = (output[o] - target[o]);

        std::vector<double> hidden_delta(hidden_size);
        for (int h = 0; h < hidden_size; ++h) {
            double error = 0.0;
            for (int o = 0; o < output_size; ++o) error += output_delta[o] * W2[h][o];
            hidden_delta[h] = (hidden[h] > 0) ? error : 0.0;
        }

        for (int o = 0; o < output_size; ++o) {
            for (int h = 0; h < hidden_size; ++h) W2[h][o] -= learning_rate * output_delta[o] * hidden[h];
            b2[o] -= learning_rate * output_delta[o];
        }
        for (int h = 0; h < hidden_size; ++h) {
            for (int i = 0; i < input_size; ++i) W1[i][h] -= learning_rate * hidden_delta[h] * input[i];
            b1[h] -= learning_rate * hidden_delta[h];
        }
    }
};

struct Transition {
    std::vector<double> state;
    int action;
    double reward;
    std::vector<double> next_state;
    bool done;
};

// --- AGENTE DQN ---
class DQNAgent {
public:
    SimpleNeuralNet nn;
    double gamma = 0.95;
    double epsilon = 1.0;
    double epsilon_min = 0.05;
    double epsilon_decay = 0.9993; // Decay más lento para 2D
    std::deque<Transition> memory;
    int batch_size = 64; // Batch más grande para estabilidad
    int max_memory = 5000;

    DQNAgent(int input, int hidden, int output) 
        : nn(input, hidden, output, 0.005) {} // Learning rate más bajo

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

// --- ENTORNO 2D (NxN) ---
class GridEnvironment {
    int size; // N
    int px, py; // Posición Agente
    int gx, gy; // Posición Goal
    std::vector<std::pair<int, int>> traps; // Obstáculos

public:
    GridEnvironment(int n) : size(n) {
        // Configuración fija para N=5 para probar consistencia
        // (0,0) Start -> (4,4) Goal
        gx = n-1; gy = n-1;
        
        // Trampas simples (formando una barrera parcial)
        traps = {{1, 1}, {1, 2}, {3, 2}, {3, 3}, {2, 4}}; 
    }

    int get_state_size() { return size * size; } // One-hot aplanado
    int get_action_size() { return 4; } // 0:Arr, 1:Abj, 2:Izq, 3:Der

    std::vector<double> reset() {
        px = 0; py = 0;
        return get_encoded_state();
    }

    // Convierte coord (x,y) a vector one-hot de tamaño N*N
    std::vector<double> get_encoded_state() {
        std::vector<double> state(size * size, 0.0);
        int idx = py * size + px; // Flatten index
        state[idx] = 1.0;
        return state;
    }

    std::pair<double, bool> step(int action) {
        // Acciones: 0:Up, 1:Down, 2:Left, 3:Right
        int old_x = px; int old_y = py;

        if (action == 0) py--;
        else if (action == 1) py++;
        else if (action == 2) px--;
        else if (action == 3) px++;

        // Límites del mapa (Paredes)
        if (px < 0) px = 0;
        if (px >= size) px = size - 1;
        if (py < 0) py = 0;
        if (py >= size) py = size - 1;

        // Choque con pared (no se mueve) -> castigo leve
        if (px == old_x && py == old_y) return {-2.0, false};

        // Meta
        if (px == gx && py == gy) return {50.0, true};

        // Trampas
        for(auto t : traps) {
            if (px == t.first && py == t.second) return {-50.0, true};
        }

        // Paso normal (costo por moverse para incentivar camino corto)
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
    int N = 5; // Grid 5x5
    GridEnvironment env(N);
    
    // Input: 25 neuronas (5x5), Hidden: 64 neuronas (más capacidad), Output: 4 acciones
    DQNAgent agent(env.get_state_size(), 64, env.get_action_size());

    int episodes = 4000; 

    std::cout << "--- Entrenamiento GridWorld 2D (" << N << "x" << N << ") ---\n";
    std::cout << "A=Agente, G=Meta, X=Trampa\n";

    for (int e = 0; e < episodes; ++e) {
        auto state = env.reset();
        double total_reward = 0;
        bool done = false;
        int steps = 0;

        while (!done && steps < 50) { // Max steps para evitar bucles infinitos al inicio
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
            std::cout << "Ep: " << std::setw(4) << e + 1 
                      << " | Rwd: " << std::setw(4) << total_reward 
                      << " | Eps: " << std::fixed << std::setprecision(3) << agent.epsilon << std::endl;
        }
    }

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