# Directories
BIN_DIR := ./bin
SRC_DIR := ./tests
IMGUI_DIR = ./imgui
OBJ_DIR := $(BIN_DIR)/obj
STB_DIR := ./stb
SHADER_DIR := ./shaders
GRID_DIR := ./util/grid

# Compiler and flags
CXX := g++
BASE_CXXFLAGS = -std=c++23 -O3 -fopenmp -march=native -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends -I$(STB_DIR) 
BASE_CXXFLAGS += -g
BASE_CXXFLAGS += `pkg-config --cflags glfw3`

LINUX_GL_LIBS = -lGL -ltbb -lvulkan
PKG_FLAGS := $(LINUX_GL_LIBS) `pkg-config --static --cflags --libs glfw3`
BASE_CXXFLAGS += $(PKG_FLAGS) -DVULKAN_SUPPORT

CFLAGS = $(BASE_CXXFLAGS)
LDFLAGS := -L./imgui -limgui -lGL

# Test if AVX is supported (run once, store result)
AVX_SUPPORTED := $(shell echo "int main(){}" | $(CXX) -mavx -x c++ -o /dev/null - 2>/dev/null && echo "yes" || echo "no")
SSE2_SUPPORTED := $(shell echo "int main(){}" | $(CXX) -msse2 -x c++ -o /dev/null - 2>/dev/null && echo "yes" || echo "no")

# Set SIMD flags based on detection
ifeq ($(AVX_SUPPORTED),yes)
    SIMD_CXXFLAGS = -mavx2 -mfma -DAVX
    $(info Building with AVX support)
else ifeq ($(SSE2_SUPPORTED),yes)
    SIMD_CXXFLAGS = -msse2 -DSSE
    $(info Building with SSE2 support (no AVX))
else
    SIMD_CXXFLAGS = -DNO_SIMD
    $(warning No SIMD support detected, building scalar version)
endif

DEPFLAGS = -MMD -MP
CXXFLAGS = $(BASE_CXXFLAGS) $(SIMD_CXXFLAGS) $(DEPFLAGS)

# Source files
# SRC := $(SRC_DIR)/ptest.cpp
# SRC := $(SRC_DIR)/naturetest.cpp
# SRC := $(SRC_DIR)/physicsroom.cpp
SRC := $(SRC_DIR)/materialtest.cpp
SUPPORT_SRC := $(IMGUI_DIR)/imgui.cpp $(IMGUI_DIR)/imgui_demo.cpp $(IMGUI_DIR)/imgui_draw.cpp $(IMGUI_DIR)/imgui_tables.cpp $(IMGUI_DIR)/imgui_widgets.cpp
SUPPORT_SRC += $(IMGUI_DIR)/backends/imgui_impl_glfw.cpp $(IMGUI_DIR)/backends/imgui_impl_opengl3.cpp
SUPPORT_SRC += $(SRC_DIR)/stb_image.cpp
SUPPORT_SRC += $(GRID_DIR)/grid3render.cpp
SUPPORT_SRC += $(GRID_DIR)/grid3physics.cpp
SUPPORT_SRC += $(GRID_DIR)/grid3edit.cpp
SRC += $(SUPPORT_SRC)
SUPPORT_OBJS = $(addprefix $(OBJ_DIR)/, $(addsuffix .o, $(basename $(notdir $(SUPPORT_SRC)))))
OBJS = $(addprefix $(OBJ_DIR)/, $(addsuffix .o, $(basename $(notdir $(SRC)))))
EDITOR_OBJS = $(OBJ_DIR)/editor.o $(OBJ_DIR)/imgui_impl_vulkan.o $(SUPPORT_OBJS)
NATUREWALK_OBJS = $(OBJ_DIR)/naturewalk.o $(OBJ_DIR)/imgui_impl_vulkan.o $(SUPPORT_OBJS)
BONSAI_OBJS = $(OBJ_DIR)/bonsai.o $(OBJ_DIR)/imgui_impl_vulkan.o $(SUPPORT_OBJS)
UNAME_S := $(shell uname -s)
EXE := $(BIN_DIR)/g2gradc
EDITOR_EXE := $(BIN_DIR)/editor
NATUREWALK_EXE := $(BIN_DIR)/naturewalk
BONSAI_EXE := $(BIN_DIR)/bonsai

GLSLC := glslc --target-env=vulkan1.3

SHADER_SRCS := $(SHADER_DIR)/fast_raytrace_hw.comp $(SHADER_DIR)/guide_gbuffer.comp $(SHADER_DIR)/smooth.comp $(SHADER_DIR)/blend.comp $(SHADER_DIR)/output_temporal.comp $(SHADER_DIR)/present.comp $(SHADER_DIR)/detail_importance.comp $(SHADER_DIR)/detail_select.comp $(SHADER_DIR)/detail_accum.comp
SHADER_SRCS += $(SHADER_DIR)/wf_init.comp $(SHADER_DIR)/wf_args.comp $(SHADER_DIR)/wf_extend.comp $(SHADER_DIR)/wf_shade.comp $(SHADER_DIR)/wf_shadow.comp $(SHADER_DIR)/wf_finalize.comp
SHADER_SRCS += $(SHADER_DIR)/vct_mip.comp $(SHADER_DIR)/guided_coeff.comp $(SHADER_DIR)/aabb_build.comp
SHADER_SRCS += $(SHADER_DIR)/ddgi_update.comp $(SHADER_DIR)/sample_plan.comp $(SHADER_DIR)/fog_light.comp $(SHADER_DIR)/far_view.comp $(SHADER_DIR)/far_view_fast.comp
SHADER_SRCS += $(SHADER_DIR)/pack.comp $(SHADER_DIR)/present_image.comp $(SHADER_DIR)/wc_resolve.comp $(SHADER_DIR)/brick_normals.comp $(SHADER_DIR)/brick_colors.comp
SHADER_SRCS += $(SHADER_DIR)/vct_voxelize_brick.comp $(SHADER_DIR)/vct_resolve_region.comp
SHADER_SRCS += $(SHADER_DIR)/svgf_reproject.comp $(SHADER_DIR)/svgf_moments.comp
SHADER_SRCS += $(SHADER_DIR)/surface_light.comp $(SHADER_DIR)/lightning.comp
SHADER_SRCS += $(SHADER_DIR)/bloom.comp $(SHADER_DIR)/ground_color.comp $(SHADER_DIR)/exposure.comp $(SHADER_DIR)/sky_map.comp
SHADER_SPVS := $(patsubst $(SHADER_DIR)/%.comp,$(BIN_DIR)/%.spv,$(SHADER_SRCS))

$(shell mkdir -p $(OBJ_DIR))

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(OBJ_DIR)/%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(OBJ_DIR)/%.o: $(IMGUI_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(OBJ_DIR)/%.o: $(IMGUI_DIR)/backends/%.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(OBJ_DIR)/%.o: $(STB_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
	
$(OBJ_DIR)/%.o: $(GRID_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

PRIMARY_TESTS := materialtestv2 physicsroom naturetest naturetestv2
PRIMARY_EXES := $(addprefix $(BIN_DIR)/,$(PRIMARY_TESTS))

all: $(EXE) $(PRIMARY_EXES) $(EDITOR_EXE) $(NATUREWALK_EXE) $(BONSAI_EXE) $(SHADER_SPVS)
	@echo "Build complete for $(UNAME_S)"

$(PRIMARY_EXES): $(BIN_DIR)/%: $(OBJ_DIR)/%.o $(SUPPORT_OBJS)
	$(CXX) -o $@ $^ $(CXXFLAGS) $(LIBS)

tests: $(EXE) $(PRIMARY_EXES) $(SHADER_SPVS)
	@echo "Primary tests built: materialtest ($(EXE)) $(PRIMARY_TESTS)"

.PHONY: all tests editor clean

-include $(wildcard $(BIN_DIR)/*.spv.d)

$(BIN_DIR)/%.spv: $(SHADER_DIR)/%.comp
	@echo "Compiling shader $< -> $@"
	$(GLSLC) -MD -MF $@.d $< -o $@

$(EXE): $(OBJS)
	$(CXX) -o $@ $^ $(CXXFLAGS) $(LIBS)

$(EDITOR_EXE): $(EDITOR_OBJS)
	$(CXX) -o $@ $^ $(CXXFLAGS) $(LIBS)

editor: $(EDITOR_EXE) $(SHADER_SPVS)
	@echo "Editor build complete for $(UNAME_S)"

$(NATUREWALK_EXE): $(NATUREWALK_OBJS)
	$(CXX) -o $@ $^ $(CXXFLAGS) $(LIBS)

$(BONSAI_EXE): $(BONSAI_OBJS)
	$(CXX) -o $@ $^ $(CXXFLAGS) $(LIBS)

-include $(wildcard $(OBJ_DIR)/*.d)

clean:
	rm -f $(OBJ_DIR)/*.d $(BIN_DIR)/*.spv.d
	rm -f $(EXE) $(PRIMARY_EXES) $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(PRIMARY_TESTS))) $(EDITOR_EXE) $(NATUREWALK_EXE) $(BONSAI_EXE) $(OBJS) $(EDITOR_OBJS) $(NATUREWALK_OBJS) $(BONSAI_OBJS) $(SHADER_SPVS)