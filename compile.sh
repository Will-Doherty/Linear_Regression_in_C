#!/usr/bin/env bash
case "$1" in
  -s) gcc -std=c99 -O2 -Wall -Wextra -pedantic single_var_linear_regression.c -o single_var_linear_regression.exe && ./single_var_linear_regression.exe ;;
  -m) gcc -std=c99 -O2 -Wall -Wextra -pedantic multi_var_linear_regression.c matrix.c -lm -o multi_var_linear_regression.exe && ./multi_var_linear_regression.exe ;;
  *)
    echo "usage: $0 {-s|-m}"
    exit 1
    ;;
esac
