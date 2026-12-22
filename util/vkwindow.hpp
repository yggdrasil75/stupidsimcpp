#ifndef VKWINDOW_HPP
#define VKWINDOW_HPP

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include "grid/grid3eigen.hpp"

class VulkanWindow {
public:
    bool init(GLFWwindow* window) {
        window_ = window;
        uint32_t extCount = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&extCount);
        if (!exts) {
            std::fprintf(stderr, "GLFW: no Vulkan surface support\n");
            return false;
        }
        Grid::vkCtx.requestPresentation(exts, extCount);
        Grid::vkCtx.createInstance();
        if (glfwCreateWindowSurface(Grid::vkCtx.instance, window, nullptr, &surface_) != VK_SUCCESS) {
            std::fprintf(stderr, "GLFW: could not create a Vulkan surface\n");
            return false;
        }
        Grid::vkCtx.setPresentSurface(surface_);
        Grid::vkCtx.init();
        if (!Grid::vkCtx.presentSurface) return false;
        Grid::vkCtx.displayDirect = true;
        device_ = Grid::vkCtx.device;

        chooseSurfaceFormat();
        createRenderPass();
        if (!createSwapchain()) return false;
        createFrames();
        createSampler();

        ImGui_ImplGlfw_InitForVulkan(window, true);
        ImGui_ImplVulkan_InitInfo info{};
        info.ApiVersion = VK_API_VERSION_1_3;
        info.Instance = Grid::vkCtx.instance;
        info.PhysicalDevice = Grid::vkCtx.primaryDevice;
        info.Device = device_;
        info.QueueFamily = Grid::vkCtx.queueFamilyIndex;
        info.Queue = Grid::vkCtx.queue;
        info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE + 8;
        info.MinImageCount = minImageCount_;
        info.ImageCount = uint32_t(images_.size());
        info.PipelineInfoMain.RenderPass = renderPass_;
        info.PipelineInfoMain.Subpass = 0;
        info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        return ImGui_ImplVulkan_Init(&info);
    }

    ImTextureID displayTexture() {
        if (!Grid::vkCtx.displayImage) return ImTextureID(0);
        if (textureGeneration_ != Grid::vkCtx.displayGeneration) {
            if (texture_) ImGui_ImplVulkan_RemoveTexture(texture_);
            texture_ = ImGui_ImplVulkan_AddTexture(sampler_, Grid::vkCtx.displayView, VK_IMAGE_LAYOUT_GENERAL);
            textureGeneration_ = Grid::vkCtx.displayGeneration;
        }
        return ImTextureID(uintptr_t(texture_));
    }
    
    void drawFrame(ImDrawData* drawData) {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window_, &fbW, &fbH);
        if (fbW <= 0 || fbH <= 0) return;
        if (rebuild_ || uint32_t(fbW) != extent_.width || uint32_t(fbH) != extent_.height) {
            if (!recreateSwapchain()) return;
        }

        Frame& f = frames_[frameIndex_];
        vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX);
        uint32_t imageIndex = 0;
        VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, f.imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            rebuild_ = true;
            return;
        }
        if (r == VK_SUBOPTIMAL_KHR) rebuild_ = true;
        vkResetFences(device_, 1, &f.fence);

        vkResetCommandBuffer(f.cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(f.cmd, &bi);
        VkClearValue clear{};
        clear.color = {{0.1f, 0.1f, 0.1f, 1.0f}};
        VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rp.renderPass = renderPass_;
        rp.framebuffer = images_[imageIndex].framebuffer;
        rp.renderArea.extent = extent_;
        rp.clearValueCount = 1;
        rp.pClearValues = &clear;
        vkCmdBeginRenderPass(f.cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
        ImGui_ImplVulkan_RenderDrawData(drawData, f.cmd);
        vkCmdEndRenderPass(f.cmd);
        vkEndCommandBuffer(f.cmd);

        const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &f.imageAvailable;
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &f.cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &images_[imageIndex].renderFinished;
        vkQueueSubmit(Grid::vkCtx.queue, 1, &si, f.fence);

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &images_[imageIndex].renderFinished;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &imageIndex;
        r = vkQueuePresentKHR(Grid::vkCtx.queue, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) rebuild_ = true;
        frameIndex_ = (frameIndex_ + 1) % FRAMES_IN_FLIGHT;
    }

    void shutdown() {
        if (!device_) return;
        vkDeviceWaitIdle(device_);
        if (texture_) ImGui_ImplVulkan_RemoveTexture(texture_);
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        destroySwapchainImages();
        if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        for (Frame& f : frames_) {
            vkDestroyFence(device_, f.fence, nullptr);
            vkDestroySemaphore(device_, f.imageAvailable, nullptr);
        }
        if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
        if (sampler_) vkDestroySampler(device_, sampler_, nullptr);
        if (renderPass_) vkDestroyRenderPass(device_, renderPass_, nullptr);
        Grid::vkCtx.displayDirect = false;
        device_ = VK_NULL_HANDLE;
    }

    bool vsync() const { return presentMode_ == VK_PRESENT_MODE_FIFO_KHR; }

private:
    static constexpr uint32_t FRAMES_IN_FLIGHT = 2;

    struct Frame {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
    };
    struct SwapImage {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkSemaphore renderFinished = VK_NULL_HANDLE;
    };

    GLFWwindow* window_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSurfaceFormatKHR format_{};
    VkPresentModeKHR presentMode_ = VK_PRESENT_MODE_FIFO_KHR;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkExtent2D extent_{};
    uint32_t minImageCount_ = 2;
    std::vector<SwapImage> images_;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    Frame frames_[FRAMES_IN_FLIGHT];
    uint32_t frameIndex_ = 0;
    bool rebuild_ = false;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSet texture_ = VK_NULL_HANDLE;
    uint64_t textureGeneration_ = ~0ull;

    void chooseSurfaceFormat() {
        VkPhysicalDevice pd = Grid::vkCtx.primaryDevice;
        uint32_t n = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, nullptr);
        std::vector<VkSurfaceFormatKHR> formats(n);
        vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, formats.data());
        format_ = formats.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : formats[0];
        for (const VkSurfaceFormatKHR& f : formats) {
            if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM)
                && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                format_ = f;
                break;
            }
        }
        vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, nullptr);
        std::vector<VkPresentModeKHR> modes(n);
        vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, modes.data());
        presentMode_ = VK_PRESENT_MODE_FIFO_KHR;
        for (VkPresentModeKHR m : modes)
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) presentMode_ = m;
    }

    void createRenderPass() {
        VkAttachmentDescription color{};
        color.format = format_.format;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        ci.attachmentCount = 1;
        ci.pAttachments = &color;
        ci.subpassCount = 1;
        ci.pSubpasses = &sub;
        ci.dependencyCount = 1;
        ci.pDependencies = &dep;
        vkCreateRenderPass(device_, &ci, nullptr, &renderPass_);
    }

    bool createSwapchain() {
        VkSurfaceCapabilitiesKHR caps;
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(Grid::vkCtx.primaryDevice, surface_, &caps);
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window_, &fbW, &fbH);
        extent_ = caps.currentExtent;
        if (extent_.width == UINT32_MAX) {
            extent_.width = std::clamp(uint32_t(fbW), caps.minImageExtent.width, caps.maxImageExtent.width);
            extent_.height = std::clamp(uint32_t(fbH), caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        if (extent_.width == 0 || extent_.height == 0) return false;
        minImageCount_ = std::max(2u, caps.minImageCount + (presentMode_ == VK_PRESENT_MODE_MAILBOX_KHR ? 1u : 0u));
        if (caps.maxImageCount > 0) minImageCount_ = std::min(minImageCount_, caps.maxImageCount);

        VkSwapchainKHR old = swapchain_;
        VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        ci.surface = surface_;
        ci.minImageCount = minImageCount_;
        ci.imageFormat = format_.format;
        ci.imageColorSpace = format_.colorSpace;
        ci.imageExtent = extent_;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        ci.presentMode = presentMode_;
        ci.clipped = VK_TRUE;
        ci.oldSwapchain = old;
        if (vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_) != VK_SUCCESS) {
            swapchain_ = old;
            return false;
        }
        if (old) vkDestroySwapchainKHR(device_, old, nullptr);

        uint32_t n = 0;
        vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
        std::vector<VkImage> imgs(n);
        vkGetSwapchainImagesKHR(device_, swapchain_, &n, imgs.data());
        images_.resize(n);
        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < n; ++i) {
            SwapImage& s = images_[i];
            s.image = imgs[i];
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = s.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = format_.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCreateImageView(device_, &vi, nullptr, &s.view);
            VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fi.renderPass = renderPass_;
            fi.attachmentCount = 1;
            fi.pAttachments = &s.view;
            fi.width = extent_.width;
            fi.height = extent_.height;
            fi.layers = 1;
            vkCreateFramebuffer(device_, &fi, nullptr, &s.framebuffer);
            vkCreateSemaphore(device_, &semInfo, nullptr, &s.renderFinished);
        }
        return true;
    }

    void destroySwapchainImages() {
        for (SwapImage& s : images_) {
            vkDestroyFramebuffer(device_, s.framebuffer, nullptr);
            vkDestroyImageView(device_, s.view, nullptr);
            vkDestroySemaphore(device_, s.renderFinished, nullptr);
        }
        images_.clear();
    }

    bool recreateSwapchain() {
        vkDeviceWaitIdle(device_);
        destroySwapchainImages();
        if (!createSwapchain()) return false;
        ImGui_ImplVulkan_SetMinImageCount(minImageCount_);
        rebuild_ = false;
        return true;
    }

    void createFrames() {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = Grid::vkCtx.queueFamilyIndex;
        vkCreateCommandPool(device_, &pi, nullptr, &commandPool_);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = commandPool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (Frame& f : frames_) {
            vkAllocateCommandBuffers(device_, &ai, &f.cmd);
            vkCreateFence(device_, &fi, nullptr, &f.fence);
            vkCreateSemaphore(device_, &si, nullptr, &f.imageAvailable);
        }
    }

    void createSampler() {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = VK_FILTER_LINEAR;
        si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.0f;
        vkCreateSampler(device_, &si, nullptr, &sampler_);
    }
};

#endif
