#include <gtest/gtest.h>
#include <htm_flow/config_loader.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>

TEST(PoolDimensions, FullFollowsLowerCellsAndUpperColumns) {
  const auto file = std::filesystem::temp_directory_path() /
      ("htm-dimensions-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".yaml");
  for (int width : {7, 53, 112}) {
    std::ofstream out(file);
    out << "layers:\n"
        << "  - columns: {cols: " << width << ", rows: 3}\n"
        << "    sequence_memory: {cells_per_column: 6}\n"
        << "    overlap: {pot_width: 5}\n"
        << "  - columns: {cols: 33, rows: 2}\n"
        << "    overlap: {pot_width: full, pot_height: full}\n"
        << "    inhibition: {width: full, height: full}\n";
    out.close();
    ASSERT_TRUE(out.good());
    const auto cfg = htm_flow::load_region_config(file.string());
    ASSERT_EQ(cfg.layers.size(), 2u);
    EXPECT_EQ(cfg.layers[0].pot_width, 5);
    EXPECT_EQ(cfg.layers[1].pot_width, 6 * width);
    EXPECT_EQ(cfg.layers[1].pot_height, 3);
    EXPECT_EQ(cfg.layers[1].inhibition_width, 33);
    EXPECT_EQ(cfg.layers[1].inhibition_height, 2);
  }
  std::filesystem::remove(file);
}
