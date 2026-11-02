# Run from Git Bash or the MSYS2 UCRT64 terminal: mingw32-make (or make)

CC      = gcc
CFLAGS  = -O2 -std=c11 -Wall -Wextra -Wpedantic -Iinclude
LDLIBS  = -lm

SRC = src/pla_exp.c src/softmax_approx.c src/recip_lut.c src/layernorm_approx.c \
      src/softmax_fixed.c src/layernorm_fixed.c

ifeq ($(OS),Windows_NT)
  LIB = build/dlha_approx.dll
  EXE = .exe
  LDFLAGS_LIB = -shared -static-libgcc
else
  LIB = build/libdlha_approx.so
  EXE =
  CFLAGS += -fPIC
  LDFLAGS_LIB = -shared
endif

TESTS = build/test_softmax_approx$(EXE) build/test_layernorm_approx$(EXE) build/test_fixed_approx$(EXE)

.PHONY: all test clean

all: $(LIB) $(TESTS)

$(LIB): $(SRC) $(wildcard include/*.h src/*.h) | build
	$(CC) $(CFLAGS) -DDLHA_BUILD_DLL $(LDFLAGS_LIB) -o $@ $(SRC) $(LDLIBS)

build/test_%$(EXE): tests/test_%.c $(SRC) $(wildcard include/*.h src/*.h) | build
	$(CC) $(CFLAGS) -o $@ $< $(SRC) $(LDLIBS)

test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; ./$$t || exit 1; done

build:
	mkdir -p build

clean:
	rm -rf build
