// Test-only probe: run identical bytes on master and the rebased candidate,
// using both NVIDIA and ZLUDA backends. Never link into release libraries.
use crate::tests::CudaApi;
use cuda_macros::test_cuda;
use cuda_types::cuda::*;
use std::{ffi::c_void, mem, ptr};

unsafe fn report_context(api: &impl CudaApi, label: &str, address: *mut c_void, expected: CUcontext) {
    let mut observed = CUcontext(ptr::null_mut());
    let status = api.cuPointerGetAttribute_unchecked(
        ptr::from_mut(&mut observed).cast(),
        CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
        CUdeviceptr_v2(address),
    );
    println!("Q29_ALLOC {label} status={status:?} matches={} null={}",
        observed == expected, observed.0.is_null());
    let mut queried = CUcontext(ptr::null_mut());
    let mut attributes = [CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT];
    let mut values = [ptr::from_mut(&mut queried).cast::<c_void>()];
    let status = api.cuPointerGetAttributes_unchecked(
        attributes.len() as u32,
        attributes.as_mut_ptr(),
        values.as_mut_ptr(),
        CUdeviceptr_v2(address),
    );
    println!("Q29_ALLOC {label}_multi status={status:?} matches={} null={}",
        queried == expected, queried.0.is_null());
}

#[test_cuda]
unsafe fn q29_alloc_host_context_and_copy(api: impl CudaApi) {
    api.cuInit(0);
    let mut context = mem::zeroed::<CUcontext>();
    api.cuCtxCreate_v2(&mut context, 0, 0);
    let mut host = ptr::null_mut::<c_void>();
    let status = api.cuMemAllocHost_v2_unchecked(&mut host, 64);
    println!("Q29_ALLOC with_context status={status:?} null={}", host.is_null());
    assert_eq!(status, CUresult::SUCCESS);
    assert!(!host.is_null());

    report_context(&api, "base_context", host, context);
    report_context(&api, "interior_context", host.cast::<u8>().add(17).cast(), context);

    let input: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(3));
    ptr::copy_nonoverlapping(input.as_ptr(), host.cast::<u8>(), input.len());
    let mut device = mem::zeroed();
    api.cuMemAlloc_v2(&mut device, input.len());

    api.cuMemcpyHtoD_v2(device, host, input.len());
    let mut output = [0u8; 64];
    api.cuMemcpyDtoH_v2(output.as_mut_ptr().cast(), device, output.len());
    assert_eq!(output, input);

    api.cuMemcpy(device, CUdeviceptr_v2(host), input.len());
    output.fill(0);
    api.cuMemcpy(CUdeviceptr_v2(output.as_mut_ptr().cast()), device, output.len());
    assert_eq!(output, input);
    println!("Q29_ALLOC directional_and_unified_copies=pass");

    api.cuMemFree_v2(device);
    api.cuMemFreeHost(host);
    // Attribute query only, never dereference the freed address.
    report_context(&api, "after_free", host, context);

    api.cuCtxSetCurrent(CUcontext(ptr::null_mut()));
    let mut current = mem::zeroed::<CUcontext>();
    api.cuCtxGetCurrent(&mut current);
    assert!(current.0.is_null());
    let mut no_context = ptr::null_mut::<c_void>();
    let no_context_status = api.cuMemAllocHost_v2_unchecked(&mut no_context, 64);
    println!("Q29_ALLOC without_context status={no_context_status:?} null={}", no_context.is_null());
    api.cuCtxSetCurrent(context);
    if no_context_status == CUresult::SUCCESS {
        assert!(!no_context.is_null());
        api.cuMemFreeHost(no_context);
    }
    api.cuCtxDestroy_v2(context);
}
