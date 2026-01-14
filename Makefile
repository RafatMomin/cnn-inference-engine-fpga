.PHONY: build clean rebuild build_debug redebug update check_update pull_update submit zip format help
.SUFFIXES: .o
.SECONDARY:

# ---------- Recursive wildcard ----------
rwildcard=$(foreach d,$(wildcard $(1:=/*)),$(call rwildcard,$d,$2) $(filter $(subst *,%,$2),$d))
GCCVERSIONLTQ9 := $(shell expr `gcc -dumpversion | cut -f1 -d.` \< 9)

# ---------- Config ----------
DEBUG ?= true
SIMD  ?= false
BDIR  = build
BIN   = $(BDIR)
SDIR  = src
EXE   = $(BIN)/ml
EXE_DEBUG = $(BIN)/ml_debug

CC_LINUX = g++
CC_WIN   = x86_64-w64-mingw32-g++ -static-libgcc -static-libstdc++ -fstack-protector
CC_ALL   = -lstdc++ -Wall -Werror -pedantic -std=c++11
CC_DEBUG = -g -Og
CC_OPT_FLAGS  = -O3 -fno-tree-pre
CC_SIMD_FLAGS = -march=native
CC_FLAGS       = $(CC_ALL) $(CC_OPT_FLAGS) $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)
CC_DEBUG_FLAGS = $(CC_ALL) $(CC_DEBUG)     $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)

# Libs
CC_FLAGS_END += -pthread
# ifeq "$(GCCVERSIONLTQ9)" "1"
#   CC_FLAGS_END += -lstdc++fs
# endif

# ---------- Includes ----------
INC = -Iinc -Isrc

# ---------- Sources ----------
# Find all sources, then exclude the duplicate-impl TU for Layer
SOURCE_FILES_RAW := $(call rwildcard, $(SDIR), *.cpp) $(call rwildcard, $(SDIR), *.c)
SOURCE_FILES     := $(filter-out $(SDIR)/layers/Layer.cpp, $(SOURCE_FILES_RAW))

HEADER_FILES = $(call rwildcard, $(SDIR), *.h)  $(call rwildcard, $(SDIR), *.hpp)

# Objects (support both .cpp and .c)
_OBJS       := $(patsubst %.cpp, %.o, $(patsubst %.c, %.o, $(SOURCE_FILES)))
OBJS        := $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS))

_OBJS_DEBUG := $(patsubst %.cpp, %_debug.o, $(patsubst %.c, %_debug.o, $(SOURCE_FILES)))
OBJS_DEBUG  := $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS_DEBUG))

# ---------- Targets ----------
all: build
update: check_update pull_update
submit: clean format build zip

build: dir_struct $(EXE)
rebuild: clean build

build_debug: dir_struct $(EXE_DEBUG)
redebug: clean build_debug

$(EXE): $(OBJS)
	$(CC_LINUX) $(CC_FLAGS) $(OBJS) -o $@ $(CC_FLAGS_END)

$(EXE_DEBUG): $(OBJS_DEBUG)
	$(CC_LINUX) $(CC_DEBUG_FLAGS) $(OBJS_DEBUG) -o $@ $(CC_FLAGS_END)

# Compile rules for .cpp and .c (release)
$(BDIR)/%.o: $(SDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CC_LINUX) $(CC_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

$(BDIR)/%.o: $(SDIR)/%.c
	@mkdir -p $(dir $@)
	$(CC_LINUX) $(CC_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

# Compile rules for .cpp and .c (debug)
$(BDIR)/%_debug.o: $(SDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CC_LINUX) $(CC_DEBUG_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

$(BDIR)/%_debug.o: $(SDIR)/%.c
	@mkdir -p $(dir $@)
	$(CC_LINUX) $(CC_DEBUG_FLAGS) -c $(INC) -o $@ $< $(CFLAGS)

# ---------- Helper targets ----------
check_update:
	@git remote add framework-upstream https://git.ece.iastate.edu/dwyer/cpre487-587-lab2.git >/dev/null 2>&1 || true
	@git fetch upstream

pull_update:
	@git pull --no-rebase framework-upstream master

zip:
	zip -9 -x Makefile -x "*.o" -r Submission.zip .
	@echo "Submission Ziped: Submission.zip"

help:
	@echo -e "487/587 ML Framework Help:\n" \
	      "\tUsage: make <target> [params]\n" \
	      "\nTargets:\n" \
	      "\tbuild:          Builds the framework (same as 'make')\n" \
	      "\t                NOTE: header changes are not detected; run 'make clean' first\n" \
	      "\trebuild:        Performs a 'clean' then 'build'\n" \
	      "\tbuild_debug:    Same as 'build' with debug info and no optimizations\n" \
	      "\tredebug:        Performs a 'clean' then 'build_debug'\n" \
	      "\tclean:          Cleans all build artifacts\n" \
	      "\tformat:         Formats all source files\n" \
	      "\tupdate:         Checks/pulls framework update\n" \
	      "\tsubmit:         Zips directory for submission\n" \
	      "\thelp:           Shows this help message"

format:
	@clang-format -i --verbose -Werror -style=file $(SOURCE_FILES) $(HEADER_FILES)

clean:
	@echo "Deleting $(shell test -d $(BDIR) && find .//$(BDIR) ! -name . -print | grep -c // || echo "0") Files in: ./$(BDIR)/"
	@rm -rf $(BDIR)/

dir_struct:
	@mkdir -p $(BDIR)/
