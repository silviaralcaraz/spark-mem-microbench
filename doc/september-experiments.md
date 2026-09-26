MODES="single_device" \
  ALLOCATOR=all DEVICE=gpu \
  ACCESS_PATTERN=sequential,random ACCESS_OP=read,write \
  MANAGED_POLICY=no_prefetch TOUCH=all \
  SIZE=4KiB,64KiB,1MiB,16MiB,24MiB,256MiB,1GiB \
  WARMUP=1 REPETITIONS=5 ACCESS_REPEATS=50 \
  RANDOM_KERNEL=shuffle LARGE_ONLY=0 \
  CAMPAIGN_NAME=single-device-gpu_until1GiB_access50 \
  ./scripts/run_campaigns.sh


 MODES="single_device" \
  ALLOCATOR=all \
  DEVICE=gpu \
  ACCESS_PATTERN=sequential,random \
  ACCESS_OP=read,write \
  MANAGED_POLICY=no_prefetch \
  SIZE=4KiB, 64KiB, 1MiB, 16MiB, 24MiB, 256MiB, 1GiB,
  2GiB, 4GiB, 8GiB, 16GiB, 32GiB \
  WARMUP=1 \
  REPETITIONS=5 \
  LARGE_ONLY=0 \
  RANDOM_KERNEL=pointer_chase \
  POINTER_CHASE_CHAINS=auto \
  CAMPAIGN_NAME=single-device-gpu_2GiB-32GiB-pointer-chase \
  ./scripts/run_campaigns.sh