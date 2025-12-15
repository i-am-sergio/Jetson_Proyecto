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

// --- RED NEURONAL SIMPLE (Optimizado con referencias) ---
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

        // Inicialización de pesos pequeños (optimizado)
        for(auto& row : W1) {
            for(auto& w : row) w = random_double(-0.1, 0.1);
        }
        for(auto& row : W2) {
            for(auto& w : row) w = random_double(-0.1, 0.1);
        }
    }

    std::pair<std::vector<double>, std::vector<double>> forward(const std::vector<double>& input) {
        std::vector<double> hidden(hidden_size, 0.0);
        std::vector<double> output(output_size, 0.0);

        // Optimizado: acceso directo a vectores internos
        for (int h = 0; h < hidden_size; ++h) {
            double& hidden_val = hidden[h];
            for (int i = 0; i < input_size; ++i) {
                hidden_val += input[i] * W1[i][h];
            }
            hidden_val += b1[h];
            if (hidden_val < 0) hidden_val = 0; // ReLU
        }

        // Optimizado: referencias para evitar múltiples accesos al vector
        for (int o = 0; o < output_size; ++o) {
            double& output_val = output[o];
            for (int h = 0; h < hidden_size; ++h) {
                output_val += hidden[h] * W2[h][o];
            }
            output_val += b2[o];
        }
        return {hidden, output};
    }

    void train_step(const std::vector<double>& input, const std::vector<double>& target) {
        auto [hidden, output] = forward(input);
        std::vector<double> output_delta(output_size);
        
        // Optimizado: referencias para output
        for (int o = 0; o < output_size; ++o) {
            output_delta[o] = (output[o] - target[o]);
        }

        std::vector<double> hidden_delta(hidden_size);
        // Optimizado: referencias y cálculo optimizado
        for (int h = 0; h < hidden_size; ++h) {
            double error = 0.0;
            for (int o = 0; o < output_size; ++o) {
                error += output_delta[o] * W2[h][o];
            }
            hidden_delta[h] = (hidden[h] > 0) ? error : 0.0;
        }

        // Optimizado: referencias para evitar múltiples accesos
        const double lr = learning_rate;
        for (int o = 0; o < output_size; ++o) {
            const double& delta_o = output_delta[o];
            const double delta_o_lr = delta_o * lr;
            for (int h = 0; h < hidden_size; ++h) {
                W2[h][o] -= delta_o_lr * hidden[h];
            }
            b2[o] -= delta_o_lr;
        }
        
        for (int h = 0; h < hidden_size; ++h) {
            const double& delta_h = hidden_delta[h];
            const double delta_h_lr = delta_h * lr;
            for (int i = 0; i < input_size; ++i) {
                W1[i][h] -= delta_h_lr * input[i];
            }
            b1[h] -= delta_h_lr;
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

// --- AGENTE DQN (Optimizado) ---
class DQNAgent {
public:
    SimpleNeuralNet nn;
    double gamma = 0.95;
    double epsilon = 1.0;
    double epsilon_min = 0.05;
    double epsilon_decay = 0.9993;
    std::deque<Transition> memory;
    int batch_size = 64;
    int max_memory = 5000;

    DQNAgent(int input, int hidden, int output) 
        : nn(input, hidden, output, 0.005) {}

    int act(const std::vector<double>& state) {
        if (random_double(0, 1) <= epsilon) return (int)random_double(0, nn.output_size - 0.01);
        auto result = nn.forward(state);
        const std::vector<double>& q_values = result.second;
        return std::distance(q_values.begin(), std::max_element(q_values.begin(), q_values.end()));
    }

    void remember(const std::vector<double>& s, int a, double r, const std::vector<double>& ns, bool d) {
        if (memory.size() >= max_memory) memory.pop_front();
        memory.push_back({s, a, r, ns, d});
    }

    void replay() {
        if (memory.size() < batch_size) return;
        
        // Optimizado: evitar copias innecesarias
        for(int i = 0; i < batch_size; ++i) {
            const Transition& t = memory[(int)random_double(0, memory.size() - 1)];
            auto fwd = nn.forward(t.state);
            std::vector<double> target = fwd.second;
            double q_update = t.reward;
            
            if (!t.done) {
                auto next_fwd = nn.forward(t.next_state);
                const std::vector<double>& next_output = next_fwd.second;
                q_update += gamma * *std::max_element(next_output.begin(), next_output.end());
            }
            
            target[t.action] = q_update;
            nn.train_step(t.state, target);
        }
        
        if (epsilon > epsilon_min) epsilon *= epsilon_decay;
    }
};

// --- ENTORNO 2D (NxN) ---
class GridEnvironment {
    int size;
    int px, py;
    int gx, gy;
    std::vector<std::pair<int, int>> traps;

public:
    GridEnvironment(int n) : size(n) {
        gx = n-1; 
        gy = n-1;
        traps = {{1, 1}, {1, 2}, {3, 2}, {3, 3}, {2, 4}};
    }

    int get_state_size() const { return size * size; }
    int get_action_size() const { return 4; }

    std::vector<double> reset() {
        px = 0; 
        py = 0;
        return get_encoded_state();
    }

    std::vector<double> get_encoded_state() const {
        std::vector<double> state(size * size, 0.0);
        state[py * size + px] = 1.0;
        return state;
    }

    std::pair<double, bool> step(int action) {
        int old_x = px, old_y = py;

        switch(action) {
            case 0: py--; break; // Up
            case 1: py++; break; // Down
            case 2: px--; break; // Left
            case 3: px++; break; // Right
        }

        // Límites del mapa
        if (px < 0) px = 0;
        if (px >= size) px = size - 1;
        if (py < 0) py = 0;
        if (py >= size) py = size - 1;

        // Choque con pared
        if (px == old_x && py == old_y) return {-2.0, false};

        // Meta
        if (px == gx && py == gy) return {50.0, true};

        // Trampas (optimizado con referencia)
        for(const auto& t : traps) {
            if (px == t.first && py == t.second) return {-50.0, true};
        }

        // Paso normal
        return {-1.0, false};
    }

    void render() const {
        for(int y = 0; y < size; ++y) {
            for(int x = 0; x < size; ++x) {
                if(x == px && y == py) std::cout << "A ";
                else if(x == gx && y == gy) std::cout << "G ";
                else {
                    bool is_trap = false;
                    for(const auto& t : traps) {
                        if(t.first == x && t.second == y) {
                            is_trap = true;
                            break;
                        }
                    }
                    std::cout << (is_trap ? "X " : ". ");
                }
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
};

int main() {
    int N = 5;
    GridEnvironment env(N);
    DQNAgent agent(env.get_state_size(), 64, env.get_action_size());
    int episodes = 4000;

    std::cout << "--- Entrenamiento GridWorld 2D (" << N << "x" << N << ") ---\n";
    std::cout << "A=Agente, G=Meta, X=Trampa\n";

    for (int e = 0; e < episodes; ++e) {
        auto state = env.reset();
        double total_reward = 0;
        bool done = false;
        int steps = 0;

        while (!done && steps < 50) {
            int action = agent.act(state);
            auto [reward, is_done] = env.step(action);
            auto next_state = env.get_encoded_state();
            
            agent.remember(state, action, reward, next_state, is_done);
            agent.replay();

            state = std::move(next_state);
            total_reward += reward;
            done = is_done;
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
        auto [reward, is_done] = env.step(action);
        
        std::string act_str[] = {"Arriba", "Abajo", "Izquierda", "Derecha"};
        std::cout << "--> " << act_str[action] << "\n";
        
        state = env.get_encoded_state();
        done = is_done;
        env.render();
        steps++;

        if(done) {
            std::cout << (reward > 0 ? "!!! META ALCANZADA !!!\n" : "!!! TRAMPA MORTAL !!!\n");
        }
    }

    return 0;
}