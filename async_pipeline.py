import concurrent.futures

class AsyncPipeline:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def process_async(self, text):
        # CPU pre-clean in parallel
        cpu_future = self.executor.submit(self.pipeline.fast_cpu_pass, text)

        # GPU grammar in parallel
        gpu_future = self.executor.submit(self.pipeline.fast_gpu_pass, text)

        cpu_result = cpu_future.result()
        gpu_result = gpu_future.result()

        # Merge best of both worlds
        final = self.pipeline.merge_results(cpu_result, gpu_result)
        return final