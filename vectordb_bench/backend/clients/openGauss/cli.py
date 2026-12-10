import os
from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB

from ....cli.cli import (
    CommonTypedDict,
    HNSWFlavor1,
    IVFFlatTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    get_custom_case_config,
    run,
)


class openGaussTypedDict(CommonTypedDict):
    user_name: Annotated[str, click.option("--user-name", type=str, help="Db username", required=True)]
    password: Annotated[
        str,
        click.option(
            "--password",
            type=str,
            help="openGauss database password",
            default=lambda: os.environ.get("POSTGRES_PASSWORD", ""),
            show_default="$POSTGRES_PASSWORD",
        ),
    ]

    host: Annotated[str, click.option("--host", type=str, help="Db host", required=True)]
    port: Annotated[int, click.option("--port", type=int, help="Db port", required=True)]
    db_name: Annotated[str, click.option("--db-name", type=str, help="Db name", required=True)]
    distributed: Annotated[
        bool,
        click.option("--distributed/--no-distributed", default=False, help="Create an SPQ distributed table"),
    ]
    shard_count: Annotated[
        int,
        click.option("--shard-count", type=int, default=4, show_default=True, help="Number of SPQ shards"),
    ]
    distribution_column: Annotated[
        str,
        click.option("--distribution-column", type=str, default="id", show_default=True),
    ]
    dn_nodes: Annotated[
        str,
        click.option("--dn-nodes", type=str, default="", help="Comma-separated DN node names"),
    ]
    maintenance_work_mem: Annotated[
        str | None,
        click.option(
            "--maintenance-work-mem",
            type=str,
            help="Sets the maximum memory to be used for maintenance operations (index creation). "
            "Can be entered as string with unit like '64GB' or as an integer number of KB."
            "This will set the parameters: max_parallel_maintenance_workers,"
            " max_parallel_workers & table(parallel_workers)",
            required=False,
        ),
    ]
    max_parallel_workers: Annotated[
        int | None,
        click.option(
            "--max-parallel-workers",
            type=int,
            help="Sets the maximum number of parallel processes per maintenance operation (index creation)",
            required=False,
        ),
    ]


class openGaussNPUTypedDict(TypedDict):
    """Session GUC that offloads ivfflat search to an Ascend NPU.

    The companion switches `enable_ivfflat_npu`, `cache_data_on_npu` and
    `ivfflat_npubind_info` are postmaster-level and must be set on the server.
    """

    enable_npu: Annotated[
        str | None,
        click.option(
            "--enable-npu",
            type=click.Choice(["on", "off"], case_sensitive=False),
            help="Session GUC enable_npu; requires the server to be started with enable_ivfflat_npu=on",
        ),
    ]


class openGaussIVFFlatTypedDict(openGaussTypedDict, IVFFlatTypedDict, openGaussNPUTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussIVFFlatTypedDict)
def openGaussIVFFlat(
    **parameters: Unpack[openGaussIVFFlatTypedDict],
):
    from .config import openGaussConfig, openGaussIVFFlatConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussIVFFlatConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            enable_npu=parameters["enable_npu"],
        ),
        **parameters,
    )


class openGaussHNSWTypedDict(openGaussTypedDict, HNSWFlavor1):
    hnsw_earlystop_threshold: Annotated[
        int | None,
        click.option("--hnsw-earlystop-threshold", type=int, help="Query GUC hnsw_earlystop_threshold"),
    ]
    hnsw_iterative_scan: Annotated[
        str | None,
        click.option(
            "--hnsw-iterative-scan",
            type=click.Choice(["off", "relaxed_order", "strict_order"], case_sensitive=False),
            help="Query GUC hnsw_iterative_scan",
        ),
    ]
    hnsw_max_scan_tuples: Annotated[
        int | None,
        click.option("--hnsw-max-scan-tuples", type=int, help="Query GUC hnsw_max_scan_tuples"),
    ]
    hnsw_use_mmap: Annotated[
        str | None,
        click.option(
            "--hnsw-use-mmap",
            type=click.Choice(["on", "off"], case_sensitive=False),
            help="Query GUC hnsw_use_mmap",
        ),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussHNSWTypedDict)
def openGaussHNSW(
    **parameters: Unpack[openGaussHNSWTypedDict],
):
    from .config import openGaussConfig, openGaussHNSWConfig

    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussHNSWConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            hnsw_earlystop_threshold=parameters["hnsw_earlystop_threshold"],
            hnsw_iterative_scan=parameters["hnsw_iterative_scan"],
            hnsw_max_scan_tuples=parameters["hnsw_max_scan_tuples"],
            hnsw_use_mmap=parameters["hnsw_use_mmap"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussHNSWPQTypedDict(openGaussTypedDict, HNSWFlavor1):
    pq_m: Annotated[int | None, click.option("--pq_m", type=int, help="hnsw_pq_m")]
    pq_ksub: Annotated[int | None, click.option("--pq_ksub", type=int, help="hnsw_pq_ksub")]
    hnsw_earlystop_threshold: Annotated[
        int | None, click.option("--hnsw_earlystop_threshold", type=int, help="hnsw_earlystop_threshold")
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussHNSWPQTypedDict)
def openGaussHNSWPQ(
    **parameters: Unpack[openGaussHNSWPQTypedDict],
):
    from .config import openGaussConfig, openGaussHNSWPQConfig

    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussHNSWPQConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            pq_m=parameters["pq_m"],
            hnsw_earlystop_threshold=parameters["hnsw_earlystop_threshold"],
            pq_ksub=parameters["pq_ksub"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussRBQTypedDict(TypedDict):
    """Shared RaBitQ build options and query GUCs."""

    rabitq_refine_type: Annotated[
        str | None,
        click.option("--rabitq-refine-type", type=str, default="sq8", show_default=True, help="rabitq_refine_type"),
    ]
    rabitq_fht: Annotated[
        str | None,
        click.option(
            "--rabitq-fht",
            type=click.Choice(["on", "off"], case_sensitive=False),
            default="off",
            show_default=True,
            help="rabitq_fht",
        ),
    ]
    rbq_query_bits: Annotated[
        int | None,
        click.option("--rbq-query-bits", type=int, help="Query GUC rbq_query_bits"),
    ]
    rbq_refinek: Annotated[
        float | None,
        click.option("--rbq-refinek", type=float, help="Query GUC rbq_refinek"),
    ]
    rbq_sample_rows: Annotated[
        int | None,
        click.option("--rbq-sample-rows", type=int, help="Query GUC rbq_sample_rows"),
    ]


class openGaussHNSWRBQTypedDict(openGaussTypedDict, HNSWFlavor1, openGaussRBQTypedDict):
    hnsw_earlystop_threshold: Annotated[
        int | None,
        click.option("--hnsw-earlystop-threshold", type=int, help="Query GUC hnsw_earlystop_threshold"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussHNSWRBQTypedDict)
def openGaussHNSWRBQ(**parameters: Unpack[openGaussHNSWRBQTypedDict]):
    from .config import openGaussConfig, openGaussHNSWRBQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussHNSWRBQConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            rabitq_refine_type=parameters["rabitq_refine_type"],
            rabitq_fht=parameters["rabitq_fht"],
            rbq_query_bits=parameters["rbq_query_bits"],
            rbq_refinek=parameters["rbq_refinek"],
            rbq_sample_rows=parameters["rbq_sample_rows"],
            hnsw_earlystop_threshold=parameters["hnsw_earlystop_threshold"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussIVFPQTypedDict(openGaussTypedDict, IVFFlatTypedDict, openGaussNPUTypedDict):
    pq_m: Annotated[int | None, click.option("--pq-m", type=int, default=8, show_default=True, help="ivfpq pq_m")]
    pq_ksub: Annotated[
        int | None,
        click.option("--pq-ksub", type=int, default=256, show_default=True, help="ivfpq pq_ksub"),
    ]
    by_residual: Annotated[
        str | None,
        click.option(
            "--by-residual",
            type=click.Choice(["on", "off"], case_sensitive=False),
            default="off",
            show_default=True,
            help="ivfpq by_residual",
        ),
    ]
    ivfpq_kreorder: Annotated[
        int | None,
        click.option("--ivfpq-kreorder", type=int, help="Query GUC ivfpq_kreorder"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussIVFPQTypedDict)
def openGaussIVFPQ(**parameters: Unpack[openGaussIVFPQTypedDict]):
    from .config import openGaussConfig, openGaussIVFPQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussIVFPQConfig(
            lists=parameters["lists"],
            probes=parameters["probes"],
            pq_m=parameters["pq_m"],
            pq_ksub=parameters["pq_ksub"],
            by_residual=parameters["by_residual"],
            ivfpq_kreorder=parameters["ivfpq_kreorder"],
            enable_npu=parameters["enable_npu"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussDiskANNTypedDict(openGaussTypedDict):
    index_size: Annotated[
        int, click.option("--index-size", type=click.IntRange(16, 1000), default=100, show_default=True)
    ]
    diskann_probes: Annotated[
        int, click.option("--diskann-probes", type=click.IntRange(1, 32768), default=128, show_default=True)
    ]


class openGaussDiskANNPQTypedDict(openGaussDiskANNTypedDict):
    pq_m: Annotated[int, click.option("--pq-m", type=click.IntRange(1, 192), default=8, show_default=True)]


def _run_diskann(parameters, config_type, **quantization):
    from .config import openGaussConfig

    if parameters["distributed"]:
        raise click.BadOptionUsage("--distributed", "openGauss DiskANN benchmarks require a local table")
    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=config_type(
            index_size=parameters["index_size"],
            diskann_probes=parameters["diskann_probes"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
            **quantization,
        ),
        **parameters,
    )


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussDiskANNTypedDict)
def openGaussDiskANN(**parameters: Unpack[openGaussDiskANNTypedDict]):
    from .config import openGaussDiskANNConfig

    _run_diskann(parameters, openGaussDiskANNConfig)


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussDiskANNPQTypedDict)
def openGaussDiskANNPQ(**parameters: Unpack[openGaussDiskANNPQTypedDict]):
    from .config import openGaussDiskANNPQConfig

    _run_diskann(parameters, openGaussDiskANNPQConfig, pq_m=parameters["pq_m"])


class openGaussIVFRBQTypedDict(openGaussTypedDict, IVFFlatTypedDict, openGaussRBQTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussIVFRBQTypedDict)
def openGaussIVFRBQ(**parameters: Unpack[openGaussIVFRBQTypedDict]):
    from .config import openGaussConfig, openGaussIVFRBQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussIVFRBQConfig(
            lists=parameters["lists"],
            probes=parameters["probes"],
            rabitq_refine_type=parameters["rabitq_refine_type"],
            rabitq_fht=parameters["rabitq_fht"],
            rbq_query_bits=parameters["rbq_query_bits"],
            rbq_refinek=parameters["rbq_refinek"],
            rbq_sample_rows=parameters["rbq_sample_rows"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussGVGraphTypedDict(openGaussTypedDict):
    graph_degree: Annotated[
        int | None,
        click.option("--graph-degree", type=int, default=48, show_default=True, help="gv_graph graph_degree"),
    ]
    subgraph_count: Annotated[
        int | None,
        click.option("--subgraph-count", type=int, default=2, show_default=True, help="gv_graph subgraph_count"),
    ]
    num_parallels: Annotated[
        int | None,
        click.option(
            "--num-parallels",
            type=int,
            default=32,
            show_default=True,
            help="gv_graph num_parallels (index build parallelism)",
        ),
    ]
    quantization_type: Annotated[
        str | None,
        click.option(
            "--quantization-type",
            type=str,
            default="lvq",
            show_default=True,
            help="gv_graph quantization_type",
        ),
    ]
    storage_type: Annotated[
        str,
        click.option(
            "--storage-type",
            type=click.Choice(["astore", "ustore"], case_sensitive=False),
            default="astore",
            show_default=True,
            help="Storage engine for the table and the gv_graph index",
        ),
    ]
    prune_alg: Annotated[
        str | None,
        click.option(
            "--prune-alg",
            type=click.Choice(["vamana", "npu_knn"], case_sensitive=False),
            default="vamana",
            show_default=True,
            help="gv_graph prune algorithm; npu_knn requires an Ascend NPU",
        ),
    ]
    build_with_quantized_vector: Annotated[
        bool,
        click.option(
            "--build-with-quantized-vector/--no-build-with-quantized-vector",
            type=bool,
            default=False,
            show_default=True,
            help="gv_graph build_with_quantized_vector",
        ),
    ]
    enable_neighbor_embedded: Annotated[
        bool,
        click.option(
            "--enable-neighbor-embedded/--no-enable-neighbor-embedded",
            type=bool,
            default=False,
            show_default=True,
            help="gv_graph enable_neighbor_embedded",
        ),
    ]
    enable_vector_copy: Annotated[
        bool,
        click.option(
            "--enable-vector-copy/--no-enable-vector-copy",
            type=bool,
            default=False,
            show_default=True,
            help="gv_graph enable_vector_copy",
        ),
    ]
    gv_graph_nprobes: Annotated[
        int | None,
        click.option(
            "--nprobes",
            "gv_graph_nprobes",
            type=int,
            default=128,
            show_default=True,
            help="gv_graph search width, sets session GUC gv_graph_nprobes",
        ),
    ]
    npu_device_mask: Annotated[
        int | None,
        click.option(
            "--npu-device-mask",
            type=int,
            help="Bitmask of NPU devices used by gv_index; pass 1 when a single device is "
            "forwarded into the container (it becomes ACL device 0). Only meaningful with "
            "--prune-alg npu_knn",
        ),
    ]
    npu_device_max_mem: Annotated[
        int | None,
        click.option("--npu-device-max-mem", type=int, help="Max NPU device memory (KB) for a gv_index build"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussGVGraphTypedDict)
def openGaussGVGraph(
    **parameters: Unpack[openGaussGVGraphTypedDict],
):
    from .config import openGaussConfig, openGaussGVGraphConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussGVGraphConfig(
            distributed=parameters["distributed"],
            shard_count=parameters["shard_count"],
            distribution_column=parameters["distribution_column"],
            dn_nodes=parameters["dn_nodes"],
            graph_degree=parameters["graph_degree"],
            subgraph_count=parameters["subgraph_count"],
            num_parallels=parameters["num_parallels"],
            quantization_type=parameters["quantization_type"],
            build_with_quantized_vector=parameters["build_with_quantized_vector"],
            enable_neighbor_embedded=parameters["enable_neighbor_embedded"],
            enable_vector_copy=parameters["enable_vector_copy"],
            storage_type=parameters["storage_type"],
            prune_alg=parameters["prune_alg"],
            gv_graph_nprobes=parameters["gv_graph_nprobes"],
            npu_device_mask=parameters["npu_device_mask"],
            npu_device_max_mem=parameters["npu_device_max_mem"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )
