/*
 * No-op provider for librocprofiler-sdk.so.1 (SONAME 1).
 *
 * Debian has no rocprofiler-sdk package (only librocprofiler-register), but
 * PyTorch's libtorch_cpu.so has a hard DT_NEEDED on librocprofiler-sdk.so.1
 * and imports 19 rocprofiler_* entry points, so `import torch` fails without a
 * provider.
 *
 * Every entry point returns ROCPROFILER_STATUS_ERROR, i.e. "rocprofiler is
 * unavailable" -- the path PyTorch takes when the SDK cannot be initialised:
 * ROCm activity profiling stays off, kernels / hipBLAS / RCCL are untouched.
 *
 * Types mirror <rocprofiler-sdk/fwd.h> (handle-wrapper structs, plain
 * pointers) so the prototypes match the real ABI; the SDK headers themselves
 * are not used because they pull in hsakmt/hsakmttypes.h, which Debian does
 * not ship either.
 *
 * Build + install:
 *   gcc -O2 -fPIC -shared -Wl,-soname,librocprofiler-sdk.so.1 \
 *       -o librocprofiler-sdk.so.1.0.0 stub.c
 *   install -Dm644 librocprofiler-sdk.so.1.0.0 /usr/local/lib/
 *   ln -sf librocprofiler-sdk.so.1.0.0 /usr/local/lib/librocprofiler-sdk.so.1
 *   ldconfig
 */

#include <stddef.h>
#include <stdint.h>

#define ROCPROFILER_STATUS_ERROR 1

typedef struct
{
    uint64_t handle;
} rocprofiler_context_id_t, rocprofiler_buffer_id_t;

typedef uint32_t          rocprofiler_tracing_operation_t;
typedef uint32_t          rocprofiler_status_t;
typedef int32_t           rocprofiler_buffer_policy_t;
typedef int32_t           rocprofiler_agent_version_t;
typedef uint32_t          rocprofiler_buffer_tracing_kind_t;
typedef uint32_t          rocprofiler_callback_tracing_kind_t;
typedef struct            rocprofiler_callback_tracing_record_t
{
    uint64_t opaque[8];
} rocprofiler_callback_tracing_record_t;

typedef void (*rocprofiler_configure_func_t)(void);
typedef void (*rocprofiler_buffer_tracing_cb_t)(void);
typedef void (*rocprofiler_callback_tracing_cb_t)(void);
typedef int (*rocprofiler_buffer_tracing_kind_cb_t)(uint32_t, void*);
typedef int (*rocprofiler_buffer_tracing_kind_operation_cb_t)(uint32_t, uint32_t, void*);
typedef int (*rocprofiler_callback_tracing_kind_cb_t)(uint32_t, void*);
typedef int (*rocprofiler_callback_tracing_kind_operation_cb_t)(uint32_t, uint32_t, void*);
typedef int (*rocprofiler_callback_tracing_operation_args_cb_t)(void*, void*);
typedef int (*rocprofiler_query_available_agents_cb_t)(void*, void*);

static rocprofiler_status_t
fail(void)
{
    return ROCPROFILER_STATUS_ERROR;
}

rocprofiler_status_t
rocprofiler_create_context(rocprofiler_context_id_t* context_id)
{
    if(context_id != NULL) context_id->handle = 0;
    return fail();
}

rocprofiler_status_t
rocprofiler_start_context(rocprofiler_context_id_t context_id)
{
    (void)context_id;
    return fail();
}

rocprofiler_status_t
rocprofiler_stop_context(rocprofiler_context_id_t context_id)
{
    (void)context_id;
    return fail();
}

rocprofiler_status_t
rocprofiler_context_is_valid(rocprofiler_context_id_t context_id, int* status)
{
    (void)context_id;
    if(status != NULL) *status = 0;
    return fail();
}

rocprofiler_status_t
rocprofiler_is_initialized(int* status)
{
    if(status != NULL) *status = 0; /* 0 == not initialised */
    return fail();
}

rocprofiler_status_t
rocprofiler_force_configure(rocprofiler_configure_func_t configure_func)
{
    (void)configure_func;
    return fail();
}

rocprofiler_status_t
rocprofiler_create_buffer(rocprofiler_context_id_t    context,
                          size_t                      size,
                          size_t                      watermark,
                          rocprofiler_buffer_policy_t policy,
                          rocprofiler_buffer_tracing_cb_t callback,
                          void*                       callback_data,
                          rocprofiler_buffer_id_t*    buffer_id)
{
    (void)context;
    (void)size;
    (void)watermark;
    (void)policy;
    (void)callback;
    (void)callback_data;
    if(buffer_id != NULL) buffer_id->handle = 0;
    return fail();
}

rocprofiler_status_t
rocprofiler_flush_buffer(rocprofiler_buffer_id_t buffer_id)
{
    (void)buffer_id;
    return fail();
}

rocprofiler_status_t
rocprofiler_configure_buffer_tracing_service(rocprofiler_context_id_t          context_id,
                                             rocprofiler_buffer_tracing_kind_t kind,
                                             const rocprofiler_tracing_operation_t* operations,
                                             size_t                             operations_count,
                                             rocprofiler_buffer_id_t            buffer_id)
{
    (void)context_id;
    (void)kind;
    (void)operations;
    (void)operations_count;
    (void)buffer_id;
    return fail();
}

rocprofiler_status_t
rocprofiler_configure_callback_tracing_service(rocprofiler_context_id_t             context_id,
                                               rocprofiler_callback_tracing_kind_t  kind,
                                               const rocprofiler_tracing_operation_t* operations,
                                               size_t operations_count,
                                               rocprofiler_callback_tracing_cb_t callback,
                                               void*                               callback_args)
{
    (void)context_id;
    (void)kind;
    (void)operations;
    (void)operations_count;
    (void)callback;
    (void)callback_args;
    return fail();
}

rocprofiler_status_t
rocprofiler_iterate_buffer_tracing_kinds(rocprofiler_buffer_tracing_kind_cb_t callback, void* data)
{
    (void)callback;
    (void)data;
    return fail();
}

rocprofiler_status_t
rocprofiler_iterate_buffer_tracing_kind_operations(rocprofiler_buffer_tracing_kind_t kind,
                                                   rocprofiler_buffer_tracing_kind_operation_cb_t callback,
                                                   void* data)
{
    (void)kind;
    (void)callback;
    (void)data;
    return fail();
}

rocprofiler_status_t
rocprofiler_query_buffer_tracing_kind_name(rocprofiler_buffer_tracing_kind_t kind,
                                           const char**                      name,
                                           uint64_t*                         name_len)
{
    (void)kind;
    if(name != NULL) *name = "unavailable";
    if(name_len != NULL) *name_len = 11;
    return fail();
}

rocprofiler_status_t
rocprofiler_query_buffer_tracing_kind_operation_name(rocprofiler_buffer_tracing_kind_t kind,
                                                     rocprofiler_tracing_operation_t   operation,
                                                     const char**                      name,
                                                     uint64_t*                         name_len)
{
    (void)kind;
    (void)operation;
    if(name != NULL) *name = "unavailable";
    if(name_len != NULL) *name_len = 11;
    return fail();
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kinds(rocprofiler_callback_tracing_kind_cb_t callback,
                                           void*                                  data)
{
    (void)callback;
    (void)data;
    return fail();
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kind_operations(rocprofiler_callback_tracing_kind_t kind,
                                                     rocprofiler_callback_tracing_kind_operation_cb_t callback,
                                                     void* data)
{
    (void)kind;
    (void)callback;
    (void)data;
    return fail();
}

rocprofiler_status_t
rocprofiler_iterate_callback_tracing_kind_operation_args(rocprofiler_callback_tracing_record_t record,
                                                         rocprofiler_callback_tracing_operation_args_cb_t callback,
                                                         int32_t                               max_dereference_count,
                                                         void*                                 user_data)
{
    (void)record;
    (void)callback;
    (void)max_dereference_count;
    (void)user_data;
    return fail();
}

rocprofiler_status_t
rocprofiler_query_callback_tracing_kind_name(rocprofiler_callback_tracing_kind_t kind,
                                             const char**                        name,
                                             uint64_t*                           name_len)
{
    (void)kind;
    if(name != NULL) *name = "unavailable";
    if(name_len != NULL) *name_len = 11;
    return fail();
}

rocprofiler_status_t
rocprofiler_query_callback_tracing_kind_operation_name(rocprofiler_callback_tracing_kind_t kind,
                                                       rocprofiler_tracing_operation_t     operation,
                                                       const char**                        name,
                                                       uint64_t*                           name_len)
{
    (void)kind;
    (void)operation;
    if(name != NULL) *name = "unavailable";
    if(name_len != NULL) *name_len = 11;
    return fail();
}

rocprofiler_status_t
rocprofiler_query_available_agents(rocprofiler_agent_version_t             version,
                                   rocprofiler_query_available_agents_cb_t callback,
                                   size_t                                  agent_size,
                                   void*                                   user_data)
{
    (void)version;
    (void)callback;
    (void)agent_size;
    (void)user_data;
    return fail();
}

/*
 * rocprofiler-register hands each client library's API table to the SDK through
 * this symbol; newer ROCm userspace (e.g. RCCL built with
 * RCCL_ROCPROFILER_REGISTER=ON) aborts with a glog FATAL if it is absent.
 * Nonzero return == "SDK did not take the table", which makes register keep its
 * pass-through table, i.e. calls go straight to the real library. Prototype from
 * rocprofiler-sdk source/lib/rocprofiler-sdk/registration.hpp.
 */
int rocprofiler_set_api_table(const char* name, uint64_t lib_version,
                              uint64_t lib_instance, void** tables,
                              uint64_t num_tables) {
  (void)name; (void)lib_version; (void)lib_instance; (void)tables;
  (void)num_tables;
  return 1; /* ROCPROFILER_STATUS_ERROR: no table installed */
}
