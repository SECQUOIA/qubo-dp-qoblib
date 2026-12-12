CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -march=native
OMPFLAGS ?= -fopenmp
BUILD    := build

BINS := \
	$(BUILD)/qubo_dp_unified \
	$(BUILD)/solve_thin_level_openmp \
	$(BUILD)/solve_portfolio_dp \
	$(BUILD)/bitset_dp_mis \
	$(BUILD)/wmb_qubo \
	$(BUILD)/exact_dp \
	$(BUILD)/anytime_frontier_dp_128 \
	$(BUILD)/libtwdp.so

.PHONY: all clean

all: $(BINS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/qubo_dp_unified: src/cpp/qubo_dp_unified.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@

$(BUILD)/solve_thin_level_openmp: src/cpp/solve_thin_level_openmp.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@

$(BUILD)/solve_portfolio_dp: src/cpp/solve_portfolio_dp.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/bitset_dp_mis: src/cpp/bitset_dp_mis.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/wmb_qubo: src/cpp/wmb_qubo.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/exact_dp: src/cpp/exact_dp.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/anytime_frontier_dp_128: src/cpp/anytime_frontier_dp_128.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/libtwdp.so: src/cpp/twdp_oracle.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@

clean:
	rm -rf $(BUILD)
