#!/usr/bin/env bash
set -euo pipefail

commands=(
  "g++ main.cpp -Inumcpp/include -std=gnu++20 -O1 -o a.out"
  "g++ main.cpp -Inumcpp/include -std=gnu++20 -O2 -o a.out"
  "g++ main.cpp -Inumcpp/include -std=gnu++20 -O3 -o a.out"
  "g++ -m32 main.cpp -Inumcpp/include -std=gnu++20 -O1 -o a.out"
  "g++ -m32 main.cpp -Inumcpp/include -std=gnu++20 -O2 -o a.out"
  "g++ -m32 main.cpp -Inumcpp/include -std=gnu++20 -O3 -o a.out"
)

for cmd in "${commands[@]}"; do
    echo "========================================"
    echo "$cmd"
    if $cmd; then
        output=$(taskset -c 0 ./a.out)
        echo "$output" | tail -n 4
    else
        echo "Compilation failed for: $cmd"
    fi
    echo
done
