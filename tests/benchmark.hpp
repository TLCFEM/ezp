/*******************************************************************************
 * Copyright (C) 2025-2026 Theodore Chang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 ******************************************************************************/
/**
 * @file benchmark.hpp
 * @brief Shared helpers for the sparse solver benchmarks.
 *
 * The benchmark drivers are split by solver so that each one can be built and
 * run independently. This header holds the matrix loader and the rank-aware
 * reporter they share.
 */

#pragma once

#include <ezp/abstract/traits.hpp>

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#ifdef EZP_ENABLE_TEST
#include <catch2/catchy.hpp>
#endif

namespace ezp::test {
    using flt_t = double;

#ifdef EZP_ENABLE_TEST
    /**
     * @brief Console reporter that only writes from the root process.
     */
    class MasterConsoleReporter final : public Catch::ConsoleReporter {
        const bool is_master = ezp::get_env<>().rank() == 0;

    public:
        using Catch::ConsoleReporter::ConsoleReporter;

        void testRunStarting(Catch::TestRunInfo const& _testRunInfo) override {
            if(is_master) ConsoleReporter::testRunStarting(_testRunInfo);
        }
        void testRunEnded(Catch::TestRunStats const& _testRunStats) override {
            if(is_master) ConsoleReporter::testRunEnded(_testRunStats);
        }
        void testCaseStarting(Catch::TestCaseInfo const& testInfo) override {
            if(is_master) ConsoleReporter::testCaseStarting(testInfo);
        }
        void testCaseEnded(Catch::TestCaseStats const& _testCaseStats) override {
            if(is_master) ConsoleReporter::testCaseEnded(_testCaseStats);
        }

        void testCasePartialStarting(Catch::TestCaseInfo const& testInfo, uint64_t partNumber) override {
            if(is_master) ConsoleReporter::testCasePartialStarting(testInfo, partNumber);
        }
        void testCasePartialEnded(Catch::TestCaseStats const& testCaseStats, uint64_t partNumber) override {
            if(is_master) ConsoleReporter::testCasePartialEnded(testCaseStats, partNumber);
        }

        void sectionStarting(Catch::SectionInfo const& _sectionInfo) override {
            if(is_master) ConsoleReporter::sectionStarting(_sectionInfo);
        }
        void sectionEnded(Catch::SectionStats const& _sectionStats) override {
            if(is_master) ConsoleReporter::sectionEnded(_sectionStats);
        }
        void assertionStarting(Catch::AssertionInfo const& _assertionInfo) override {
            if(is_master) ConsoleReporter::assertionStarting(_assertionInfo);
        }
        void assertionEnded(Catch::AssertionStats const& _assertionStats) override {
            if(is_master) ConsoleReporter::assertionEnded(_assertionStats);
        }

        void benchmarkPreparing(Catch::StringRef name) override {
            if(is_master) ConsoleReporter::benchmarkPreparing(name);
        }
        void benchmarkStarting(Catch::BenchmarkInfo const& info) override {
            if(is_master) ConsoleReporter::benchmarkStarting(info);
        }
        void benchmarkEnded(Catch::BenchmarkStats<> const& stats) override {
            if(is_master) ConsoleReporter::benchmarkEnded(stats);
        }
        void benchmarkFailed(Catch::StringRef error) override {
            if(is_master) ConsoleReporter::benchmarkFailed(error);
        }
    };

    // The inline variable gives the registration external linkage, so it is
    // shared by all benchmark translation units instead of being registered
    // once per file.
    inline const Catch::ReporterRegistrar<MasterConsoleReporter> master_console_reporter{"master"};
#endif

    /**
     * @brief Loads a Matrix Market matrix in coordinate format.
     *
     * @param file_name Path to the matrix file.
     * @tparam one_based Whether the input already uses one-based indices; when
     *                   false, zero-based input is shifted to one-based.
     */
    template<bool one_based> auto prepare(const std::string_view file_name) {
        auto file = std::ifstream(file_name.data());
        if(!file.is_open()) throw std::runtime_error("Failed to open file.");

        std::string line;
        std::getline(file, line);
        int n, nnz;
        std::istringstream(line) >> n >> n >> nnz;

        std::vector<int> row, col;
        std::vector<flt_t> val;

        if(ezp::get_env<>().rank() == 0) {
            constexpr auto base = one_based ? 0 : 1;

            row.reserve(nnz);
            col.reserve(nnz);
            val.reserve(nnz);
            while(std::getline(file, line)) {
                int i, j;
                flt_t v;
                std::istringstream(line) >> i >> j >> v;
                row.push_back(i + base);
                col.push_back(j + base);
                val.push_back(v);
            }
        }

        return std::make_tuple(n, nnz, std::move(row), std::move(col), std::move(val));
    }
} // namespace ezp::test
