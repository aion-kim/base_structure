#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct SampleSpec {
    const char* filename;
    int rx, ry, rw, rh;
    uint8_t r, g, b;
};

int main(int argc, char* argv[]) {
    fs::path out_dir = (argc > 1) ? fs::path(argv[1]) : fs::path("data/input_images");
    fs::create_directories(out_dir);

    constexpr int W = 640;
    constexpr int H = 480;
    constexpr int C = 3;

    const SampleSpec specs[] = {
        {"sample_01.png",  80,  90, 120, 100, 220, 180,  40},
        {"sample_02.png", 260, 140, 140, 110,  40, 200, 220},
        {"sample_03.png", 420,  70, 110, 130, 230,  90, 180},
        {"sample_04.png", 140, 270, 160,  90, 100, 230, 120},
        {"sample_05.png", 350, 250, 130, 120, 240, 130,  50},
    };

    for (const auto& s : specs) {
        std::vector<uint8_t> img(static_cast<size_t>(W) * H * C);

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t idx = (static_cast<size_t>(y) * W + x) * C;
                // Dark conveyor belt background with subtle horizontal seam lines
                uint8_t belt = (y % 40 == 0) ? 38 : 26;
                img[idx + 0] = belt;
                img[idx + 1] = static_cast<uint8_t>(belt + 2);
                img[idx + 2] = static_cast<uint8_t>(belt + 5);

                if (x >= s.rx && x < s.rx + s.rw && y >= s.ry && y < s.ry + s.rh) {
                    img[idx + 0] = s.r;
                    img[idx + 1] = s.g;
                    img[idx + 2] = s.b;
                }
            }
        }

        fs::path out_path = out_dir / s.filename;
        int ok = stbi_write_png(out_path.string().c_str(), W, H, C, img.data(), W * C);
        if (!ok) {
            std::cerr << "Failed to write " << out_path << "\n";
            return 1;
        }
        std::cout << "Generated: " << out_path.string() << "\n";
    }

    return 0;
}
