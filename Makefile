# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Renan F. Franco da Silva, Thiago A. de Queiroz,
# Rafael C. S. Schouery

CXX = g++
CXXFLAGS ?= -std=c++23 -O3 -march=native -fopenmp-simd -DNDEBUG -flto -ffast-math

.PHONY: all record clean

all: record

record: source/RECORD

source/RECORD: source/RECORD.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

clean:
	$(RM) source/RECORD
