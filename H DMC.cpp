#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iterator>

struct Walker {
    double x, y, z;
};

// Potential function for 2p state (Fixed-Node at x=0)
double get_potential(const Walker& w, double L) {
    double r = std::sqrt(w.x*w.x + w.y*w.y + w.z*w.z);
    if (r < 1e-10) r = 1e-10;

    // Boundary conditions: Cube walls or crossing the x=0 node
    if (std::abs(w.x) > L/2.0 || std::abs(w.y) > L/2.0 || std::abs(w.z) > L/2.0 || w.x <= 0) {
        return 1e6; 
    }
    return -1.0 / r;
}

int main() {
    // Parameters
    const int target_walkers = 100000;
    const double dt = 0.005;
    const int steps = 2000;
    const double L = 8.0;

    // Random Number Generation
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> gaussian(0, std::sqrt(dt));
    std::uniform_real_distribution<double> uniform(0, 1);

    // Initialize Walkers (all in the x > 0 lobe)
    std::vector<Walker> walkers(target_walkers);
    for(auto& w : walkers) {
        w.x = uniform(gen) * (L/2.0);
        w.y = (uniform(gen) - 0.5) * L;
        w.z = (uniform(gen) - 0.5) * L;
    }

    double E_ref = -0.125;

    for (int s = 0; s < steps; ++s) {
        std::vector<Walker> next_generation;
        next_generation.reserve(walkers.size() * 1.2);

        for (auto& w : walkers) {
            // 1. Diffusion
            w.x += gaussian(gen);
            w.y += gaussian(gen);
            w.z += gaussian(gen);

            // 2. Branching
            double v = get_potential(w, L);
            double weight = std::exp(-(v - E_ref) * dt);
            int copies = static_cast<int>(std::floor(weight + uniform(gen)));

            for (int i = 0; i < copies; ++i) {
                next_generation.push_back(w);
            }
        }

        walkers = std::move(next_generation);

        // 3. Energy Feedback
        if (!walkers.empty()) {
            E_ref += (1.0 / dt) * std::log(static_cast<double>(target_walkers) / walkers.size());
        }

        if (s % 100 == 0) {
            std::cout << "Step: " << s << " | Walkers: " << walkers.size() << " | E_ref: " << E_ref << std::endl;
        }
    }

    // Save final coordinates to a CSV for plotting in Python
    std::ofstream outFile("walkers_2p.csv");
    for (const auto& w : walkers) {
        outFile << w.x << "," << w.y << "," << w.z << "\n";
    }
    std::cout << "Simulation complete. Data saved to walkers_2p.csv" << std::endl;

    return 0;
}