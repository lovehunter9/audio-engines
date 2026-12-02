"""Compile and exercise the actual allocator observer without CUDA or model weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
assert sys.platform.startswith('linux'), 'Run this check in Linux; no CUDA is required'
shared = ['-shared']
source = Path(__file__).with_name('ggml_allocations.c')
subprocess.run(['cc', '-std=c11', '-O2', '-fPIC', *shared, '-pthread', str(source),
                '-ldl', '-o', str(a.output)], check=True)
with tempfile.TemporaryDirectory() as name:
    root = Path(name)
    (root/'mock.c').write_text('''#include <stdbool.h>
#include <stdlib.h>
#include <stddef.h>
struct buffer {size_t size;};
void *ggml_backend_buft_alloc_buffer(void *t,size_t n){struct buffer *p=malloc(sizeof(*p));p->size=n+64;return p;}
void ggml_backend_buffer_free(void *p){free(p);}
void ggml_backend_buffer_set_usage(void *p,int u){}
size_t ggml_backend_buffer_get_size(void *p){return ((struct buffer*)p)->size;}
bool ggml_backend_buft_is_host(void *t){return t==(void*)2;}
const char *ggml_backend_buft_name(void *t){return t==(void*)3?"CPU":"CUDA0";}
''')
    (root/'main.c').write_text('''#include <stdio.h>
#include <stddef.h>
void *ggml_backend_buft_alloc_buffer(void*,size_t);
void ggml_backend_buffer_free(void*);
void ggml_backend_buffer_set_usage(void*,int);
int main(int n,char **v){
 void *cpu=ggml_backend_buft_alloc_buffer((void*)3,100000);
 void *host=ggml_backend_buft_alloc_buffer((void*)2,100000);
 void *w=ggml_backend_buft_alloc_buffer((void*)1,4096);
 ggml_backend_buffer_set_usage(w,1);
 void *c=ggml_backend_buft_alloc_buffer((void*)1,1024);
 ggml_backend_buffer_set_usage(c,2);
 rename(v[1],v[2]);
 ggml_backend_buffer_free(c);ggml_backend_buffer_free(w);
 ggml_backend_buffer_free(cpu);ggml_backend_buffer_free(host);
 return 0;
}''')
    library = root/'libmock.so'
    subprocess.run(['cc', '-fPIC', *shared, str(root/'mock.c'), '-o', str(library)], check=True)
    binary = root/'fixture'
    subprocess.run(['cc', str(root/'main.c'), '-L'+str(root), '-lmock', '-Wl,-rpath,'+str(root), '-o', str(binary)], check=True)
    stderr = root/'allocator.log'
    current = Path(str(stderr)+'.buffers.json')
    allocated = root/'allocated.json'
    env = dict(os.environ)
    env['LD_PRELOAD'] = str(a.output.resolve())
    with stderr.open('wb') as log:
        process = subprocess.run([str(binary), str(current), str(allocated)], env=env, stderr=log, check=True)
    before, after = json.loads(allocated.read_text()), json.loads(current.read_text())
    assert before['gpu_buffer_bytes'] == 5248 and before['weight_buffer_bytes'] == 4160
    assert before['compute_buffer_bytes'] == 1088 and before['buffer_count'] == 2
    assert after['gpu_buffer_bytes'] == 0 and after['buffer_count'] == 0 and after['complete']
    assert after['peak_buffer_bytes'] == 5248
    assert before['producer'] == 'ggml_backend_allocator' and before['pid'] > 0
print('PASS actual allocator observer: actual buffer sizes; CPU/CUDA-host excluded; weights/compute; free to zero; peak; no CUDA calls')
