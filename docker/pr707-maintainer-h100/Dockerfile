FROM ghcr.io/hongleng/rl-kernel/task19-h100@sha256:96b1d479ec222ac04180ac2ec46ced417d86c992d857a4621ea332d3587e6a5f

RUN python -I /opt/task19-h100/build_image.py --check
COPY source/ /opt/pr707-source/
COPY candidate.patch run-h100.sh /opt/pr707-validation/
WORKDIR /opt/pr707-source
ENV PYTHONPATH=/opt/pr707-source OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
RUN CUDA_VISIBLE_DEVICES= python -m pytest -q -p no:cacheprovider \
        tests/runtime/test_semantic_registry.py tests/ops/logprob/test_fused_logp_ownership.py \
    && cp /opt/task19-source/rl_engine/_C*.so rl_engine/ \
    && sha256sum rl_engine/_C*.so > /opt/pr707-validation/extension.sha256
