#include "bytespec/vulkan.hpp"
#include "shaders.hpp"

#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace bytespec::vk {
namespace {
void check(VkResult result, const char* name) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(name)+" failed, VkResult "+std::to_string(result));
}

template<class T> T info(VkStructureType type) {
    T object{};
    object.sType = type;
    return object;
}
struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    VkDeviceSize bytes{};
    void* mapped{};
};
constexpr U max_sets = 2048;
constexpr U push_bytes = 128;
}

struct Device::Impl {
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkPhysicalDeviceProperties props{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool commands{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkPipelineLayout pipeline_layout{};
    VkFence fence{};
    std::array<VkCommandBuffer,2> graphs{};
    std::array<U,2> counts{};
    U current{};
    bool recording{};
    std::vector<Buffer> buffers;
    std::vector<VkDescriptorSet> sets;
    std::map<std::pair<bool,U>,VkPipeline> pipelines;
    std::uint64_t weight_bytes{}, dispatches{}, submissions{};

    ~Impl() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyFence(device,fence,nullptr);
            vkDestroyCommandPool(device,commands,nullptr);
            for (auto [key,pipeline] : pipelines) vkDestroyPipeline(device,pipeline,nullptr);
            vkDestroyPipelineLayout(device,pipeline_layout,nullptr);
            vkDestroyDescriptorPool(device,descriptors,nullptr);
            vkDestroyDescriptorSetLayout(device,layout,nullptr);
            for (auto& b:buffers) {
                if (b.mapped) vkUnmapMemory(device,b.memory);
                vkDestroyBuffer(device,b.handle,nullptr);
                vkFreeMemory(device,b.memory,nullptr);
            }
            vkDestroyDevice(device,nullptr);
        }
        vkDestroyInstance(instance,nullptr);
    }

    void init(bool fixture) {
        auto app=info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.apiVersion=VK_API_VERSION_1_1;
        app.pApplicationName="ByteSpec";
        auto ci=info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        ci.pApplicationInfo=&app;
        check(vkCreateInstance(&ci,nullptr,&instance),"create instance");
        U n{};
        check(vkEnumeratePhysicalDevices(instance,&n,nullptr),"count devices");
        std::vector<VkPhysicalDevice> devices(n);
        check(vkEnumeratePhysicalDevices(instance,&n,devices.data()),"list devices");
        U family{};
        for (auto d:devices) {
            vkGetPhysicalDeviceProperties(d,&props);
            if (props.apiVersion<VK_API_VERSION_1_1 ||
                (!fixture && (props.vendorID!=0x8086 || props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)))
                continue;
            vkGetPhysicalDeviceQueueFamilyProperties(d,&n,nullptr);
            std::vector<VkQueueFamilyProperties> q(n);
            vkGetPhysicalDeviceQueueFamilyProperties(d,&n,q.data());
            for (family=0;family<n;++family)
                if (q[family].queueFlags&VK_QUEUE_COMPUTE_BIT) { gpu=d; break; }
            if (gpu) break;
        }
        if (!gpu) throw std::runtime_error("No eligible Vulkan compute device (requires Intel iGPU in production)");
        float priority=1;
        auto qc=info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qc.queueFamilyIndex=family;
        qc.queueCount=1;
        qc.pQueuePriorities=&priority;
        auto dc=info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        dc.queueCreateInfoCount=1;
        dc.pQueueCreateInfos=&qc;
        check(vkCreateDevice(gpu,&dc,nullptr,&device),"create device");
        vkGetDeviceQueue(device,family,0,&queue);
        auto cc=info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        cc.queueFamilyIndex=family;
        cc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device,&cc,nullptr,&commands),"command pool");
        auto ca=info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ca.commandPool=commands;
        ca.commandBufferCount=2;
        check(vkAllocateCommandBuffers(device,&ca,graphs.data()),"command buffers");
        auto fc=info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        check(vkCreateFence(device,&fc,nullptr,&fence),"fence");
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (U i=0;i<2;++i)
            bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        auto lc=info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        lc.bindingCount=2;
        lc.pBindings=bindings;
        check(vkCreateDescriptorSetLayout(device,&lc,nullptr,&layout),"descriptor layout");
        const VkDescriptorPoolSize pool{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2*max_sets};
        auto pc=info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pc.maxSets=max_sets;
        pc.poolSizeCount=1;
        pc.pPoolSizes=&pool;
        check(vkCreateDescriptorPool(device,&pc,nullptr,&descriptors),"descriptor pool");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,push_bytes};
        auto pl=info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount=1;
        pl.pSetLayouts=&layout;
        pl.pushConstantRangeCount=1;
        pl.pPushConstantRanges=&range;
        check(vkCreatePipelineLayout(device,&pl,nullptr,&pipeline_layout),"pipeline layout");
        allocate(fixture ? 32u<<20 : 512u<<20);
        std::memset(buffers[0].mapped,0,buffers[0].bytes);
        bind(buffers[0]);
    }

    Buffer& allocate(VkDeviceSize bytes) {
        if (!bytes || bytes>props.limits.maxStorageBufferRange ||
            buffers.size()>=props.limits.maxMemoryAllocationCount || buffers.size()>=max_sets)
            throw std::runtime_error("Vulkan storage budget exceeded");
        auto& b=buffers.emplace_back();
        b.bytes=bytes;
        auto bc=info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bc.size=bytes;
        bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device,&bc,nullptr,&b.handle),"storage buffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device,b.handle,&req);
        VkPhysicalDeviceMemoryProperties types{};
        vkGetPhysicalDeviceMemoryProperties(gpu,&types);
        constexpr auto needed=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        U index=types.memoryTypeCount;
        for (U i=0;i<types.memoryTypeCount;++i) {
            const auto flags=types.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits&(1u<<i)) && (flags&needed)==needed) {
                index=i;
                if (flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
            }
        }
        if (index==types.memoryTypeCount) throw std::runtime_error("No coherent UMA memory");
        auto alloc=info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        alloc.memoryTypeIndex=index;
        alloc.allocationSize=req.size;
        check(vkAllocateMemory(device,&alloc,nullptr,&b.memory),"allocate storage");
        check(vkBindBufferMemory(device,b.handle,b.memory,0),"bind storage");
        check(vkMapMemory(device,b.memory,0,bytes,0,&b.mapped),"map storage");
        return b;
    }

    U bind(const Buffer& weight) {
        auto da=info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        da.descriptorPool=descriptors;
        da.descriptorSetCount=1;
        da.pSetLayouts=&layout;
        auto& set=sets.emplace_back();
        check(vkAllocateDescriptorSets(device,&da,&set),"descriptor set");
        const VkDescriptorBufferInfo desc[]={{buffers[0].handle,0,buffers[0].bytes},
                                             {weight.handle,0,weight.bytes}};
        auto write=info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        write.dstSet=set;
        write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.descriptorCount=2;
        write.pBufferInfo=desc;
        vkUpdateDescriptorSets(device,1,&write,0,nullptr);
        return static_cast<U>(sets.size()-1);
    }

    VkPipeline pipeline(bool matrix,U kind) {
        auto& value=pipelines[{matrix,kind}];
        if (value) return value;
        auto sc=info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        sc.codeSize=matrix ? sizeof(mat_spv) : sizeof(ops_spv);
        sc.pCode=matrix ? mat_spv : ops_spv;
        VkShaderModule module{};
        check(vkCreateShaderModule(device,&sc,nullptr,&module),"shader module");
        const VkSpecializationMapEntry entry{0,0,sizeof(kind)};
        const VkSpecializationInfo spec{1,&entry,sizeof(kind),&kind};
        auto create=info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        create.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        create.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        create.stage.module=module;
        create.stage.pName="main";
        create.stage.pSpecializationInfo=&spec;
        create.layout=pipeline_layout;
        const auto result=vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&create,nullptr,&value);
        vkDestroyShaderModule(device,module,nullptr);
        check(result,"compute pipeline");
        return value;
    }

    void barrier(VkPipelineStageFlags from,VkAccessFlags src,VkPipelineStageFlags to,VkAccessFlags dst) {
        auto m=info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        m.srcAccessMask=src;
        m.dstAccessMask=dst;
        vkCmdPipelineBarrier(graphs.at(current),from,to,0,1,&m,0,nullptr,0,nullptr);
    }

    void dispatch(U id,U kind,U x,U y,U z,std::span<const U> args) {
        if (!recording || !x || !y || !z || x>65535 || y>65535 || z>65535 ||
            args.empty() || args.size_bytes()>push_bytes)
            throw std::runtime_error("Invalid Vulkan dispatch");
        constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (counts[current]++)
            barrier(compute,VK_ACCESS_SHADER_WRITE_BIT,compute,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        auto cb=graphs.at(current);
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline(id!=0,kind));
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layout,0,1,&sets.at(id),0,nullptr);
        vkCmdPushConstants(cb,pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,static_cast<U>(args.size_bytes()),args.data());
        vkCmdDispatch(cb,x,y,z);
    }
};

Device::Device(bool fixture):impl(std::make_unique<Impl>()) { impl->init(fixture); }
Device::~Device()=default;
std::span<float> Device::arena() {
    const auto& b=impl->buffers[0];
    return {static_cast<float*>(b.mapped),b.bytes/sizeof(float)};
}
U Device::weights(std::span<const std::byte> data) {
    if (data.empty() || data.size()>UINT32_MAX-3) throw std::runtime_error("Invalid Vulkan weight size");
    auto& b=impl->allocate((data.size()+3)&~std::size_t{3});
    std::memset(static_cast<std::byte*>(b.mapped)+data.size(),0,b.bytes-data.size());
    std::memcpy(b.mapped,data.data(),data.size());
    vkUnmapMemory(impl->device,b.memory);
    b.mapped=nullptr;
    impl->weight_bytes+=data.size();
    return impl->bind(b);
}
void Device::begin(U graph) {
    auto& d=*impl;
    if (d.recording) throw std::runtime_error("Already recording");
    auto start=info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    check(vkBeginCommandBuffer(d.graphs.at(graph),&start),"begin graph");
    d.current=graph;
    d.recording=true;
    d.counts[graph]=0;
    d.barrier(VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
}
void Device::mat(U weight_id,const std::array<U,11>& args) {
    const U rows=args[3], x=std::min(rows,32768u);
    if (!weight_id || !x) throw std::runtime_error("Missing matrix");
    impl->dispatch(weight_id,args[5],x,1+(rows-1)/x,std::max(1u,args[7]*args[4]),args);
}
void Device::op(Op kind,U groups,U batch,std::initializer_list<U> args) {
    impl->dispatch(0,kind,groups,batch,1,{args.begin(),args.size()});
}
void Device::finish() {
    auto& d=*impl;
    d.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    check(vkEndCommandBuffer(d.graphs.at(d.current)),"finish graph");
    d.recording=false;
}
void Device::run(U graph) {
    auto& d=*impl;
    if (d.recording) finish();
    if (!d.counts.at(graph)) throw std::runtime_error("Empty Vulkan graph");
    auto sub=info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    sub.commandBufferCount=1;
    sub.pCommandBuffers=&d.graphs.at(graph);
    check(vkResetFences(d.device,1,&d.fence),"reset fence");
    check(vkQueueSubmit(d.queue,1,&sub,d.fence),"submit graph");
    check(vkWaitForFences(d.device,1,&d.fence,VK_TRUE,UINT64_MAX),"wait for graph");
    ++d.submissions;
    d.dispatches+=d.counts[graph];
}
void Device::reset_stats() { impl->submissions=impl->dispatches=0; }
void Device::profile(std::ostream& out,U positions,U pairs) const {
    const auto& d=*impl;
    out<<"{\"positions\":"<<positions<<",\"pairs\":"<<pairs<<",\"vulkan\":{\"vendor_id\":"
       <<d.props.vendorID<<",\"device_id\":"<<d.props.deviceID<<",\"device_type\":"<<d.props.deviceType
       <<",\"submissions\":"<<d.submissions<<",\"dispatches\":"<<d.dispatches
       <<",\"weight_bytes\":"<<d.weight_bytes<<"}}\n";
}
}
