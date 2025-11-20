bunny1="data/buddha.obj"
bunny2="data/wheeler.obj"
mode="2" # 0 for cpu, 1 for cpu parallel, 2 for gpu

build/bin/meshDistCPU "${bunny1}" "${bunny2}" -m ${mode}