//! Headless command-line interface for **Yttrium (PolyStrata Edition)**.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Duration;
use yttrium_bench::{
    BenchConfig, format_markdown_report, poly_rtx8gb_matrix, quick_matrix, run_bench_suite,
};
use yttrium_gateway::{GatewayServers, KeyStore, generate_api_key};
use yttrium_gguf::{inspect_gguf_file, is_polystrata_supported_arch};
use yttrium_hub::{check_remote_fit, download_file_resumable, fetch_hf_gguf_files, load_profile};
use yttrium_hw::probe_hardware;
use yttrium_planner::{
    DraftingMode, KvCacheMode, ModelProfile, PleMode, ReasoningEffort, plan_execution,
};
use yttrium_supervisor::{
    ManagedWorker, PolyStrataRuntime, WorkerConfig, default_app_data_dir, default_models_dir,
    install_polystrata_runtime,
};
use yttrium_telemetry::{
    CollectorConfig, GatewayCounters, GatewayStats, PlanAllocationSeed, TelemetryHub,
};

#[derive(Debug, Parser)]
#[command(
    name = "yttrium",
    version,
    about = "PolyStrata-powered MoE LLM inference runtime tuned for consumer NVIDIA GPUs (8–12 GB VRAM, <=32 GB RAM)."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum KvModeArg {
    Auto,
    Fp16,
    Q8_0,
    Int8,
    Int8K,
    Fp8,
    KvBlockCacheFp16,
    KvBlockCacheQ8,
}

impl From<KvModeArg> for KvCacheMode {
    fn from(v: KvModeArg) -> Self {
        match v {
            KvModeArg::Auto => KvCacheMode::Auto,
            KvModeArg::Fp16 => KvCacheMode::Fp16,
            KvModeArg::Q8_0 => KvCacheMode::Q8_0,
            KvModeArg::Int8 => KvCacheMode::Int8,
            KvModeArg::Int8K => KvCacheMode::Int8K,
            KvModeArg::Fp8 => KvCacheMode::Fp8,
            KvModeArg::KvBlockCacheFp16 => KvCacheMode::KvBlockCacheFp16,
            KvModeArg::KvBlockCacheQ8 => KvCacheMode::KvBlockCacheQ8,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DraftingArg {
    Auto,
    Off,
    Mtp,
}

impl From<DraftingArg> for DraftingMode {
    fn from(v: DraftingArg) -> Self {
        match v {
            DraftingArg::Auto => DraftingMode::Auto,
            DraftingArg::Off => DraftingMode::Off,
            DraftingArg::Mtp => DraftingMode::Mtp,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PleArg {
    Auto,
    Mmap,
    Direct,
}

impl From<PleArg> for PleMode {
    fn from(v: PleArg) -> Self {
        match v {
            PleArg::Auto => PleMode::Auto,
            PleArg::Mmap => PleMode::Mmap,
            PleArg::Direct => PleMode::Direct,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EffortArg {
    Off,
    Low,
    High,
    Xhigh,
}

impl From<EffortArg> for ReasoningEffort {
    fn from(v: EffortArg) -> Self {
        match v {
            EffortArg::Off => ReasoningEffort::Off,
            EffortArg::Low => ReasoningEffort::Low,
            EffortArg::High => ReasoningEffort::High,
            EffortArg::Xhigh => ReasoningEffort::Xhigh,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MatrixArg {
    PolyRtx8gb,
    Quick,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Probe GPU architecture, PCIe link, CPU physical cores, and host RAM bandwidth.
    Probe {
        #[arg(long, default_value_t = 0)]
        gpu: u32,
        #[arg(long)]
        bench: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect a local GGUF v3 file (and sibling split shards) for PolyStrata compatibility.
    Inspect {
        target: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Compute an 8 GB-optimized PolyStrata execution plan without starting the worker.
    Plan {
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        gpu: u32,
        #[arg(long)]
        ctx: Option<u32>,
        #[arg(long, value_enum)]
        kv: Option<KvModeArg>,
        #[arg(long, value_enum)]
        drafting: Option<DraftingArg>,
        #[arg(long, value_enum)]
        ple: Option<PleArg>,
        #[arg(long)]
        ram_experts_mib: Option<i64>,
        #[arg(long, value_enum)]
        effort: Option<EffortArg>,
        #[arg(long)]
        json: bool,
    },
    /// Start the isolated PolyStrata worker, telemetry collector, and dual OpenAI/Anthropic gateway.
    Serve {
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        worker: Option<PathBuf>,
        #[arg(long)]
        alias: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu: u32,
        #[arg(long)]
        ctx: Option<u32>,
        #[arg(long, value_enum)]
        kv: Option<KvModeArg>,
        #[arg(long, value_enum)]
        drafting: Option<DraftingArg>,
        #[arg(long, value_enum)]
        ple: Option<PleArg>,
        #[arg(long)]
        ram_experts_mib: Option<i64>,
        #[arg(long, value_enum)]
        effort: Option<EffortArg>,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long, default_value_t = 8080)]
        worker_port: u16,
        #[arg(long, default_value_t = 8787)]
        openai_port: u16,
        #[arg(long, default_value_t = 8788)]
        anthropic_port: u16,
        #[arg(long, default_value_t = 7860)]
        control_port: u16,
        #[arg(long)]
        keystore: Option<PathBuf>,
        #[arg(long)]
        worker_log: Option<PathBuf>,
        #[arg(long)]
        print_keys: bool,
    },
    /// Download and install the pinned PolyStrata runtime, CUDA 13 DLLs, and isolated Python 3.12.
    Setup {
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Run a reproducible native-Rust PolyStrata A/B benchmark and export JSON/Markdown reports.
    Bench {
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = MatrixArg::PolyRtx8gb)]
        matrix: MatrixArg,
        #[arg(long)]
        worker: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        gpu: u32,
        #[arg(long, default_value_t = 96_000)]
        ctx: u32,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long, default_value_t = 8090)]
        worker_port: u16,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        out_md: Option<PathBuf>,
    },
    /// Download a GGUF model from Hugging Face with pre-download PolyStrata fit checks and SHA-256.
    Download {
        repo: String,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long)]
        filter: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        gpu: u32,
        #[arg(long)]
        check_only: bool,
        #[arg(long)]
        hf_token: Option<String>,
    },
}

struct ProfileOverrides {
    profile_path: Option<PathBuf>,
    model_path: Option<PathBuf>,
    alias: Option<String>,
    ctx: Option<u32>,
    kv: Option<KvModeArg>,
    drafting: Option<DraftingArg>,
    ple: Option<PleArg>,
    ram_experts_mib: Option<i64>,
    effort: Option<EffortArg>,
    default_ctx: u32,
}

fn build_profile(o: ProfileOverrides) -> Result<(ModelProfile, PathBuf)> {
    let mut profile = if let Some(path) = o.profile_path {
        load_profile(&path).with_context(|| format!("failed to load profile {}", path.display()))?
    } else if let Some(ref model) = o.model_path {
        ModelProfile::default_for_model(
            o.alias
                .clone()
                .unwrap_or_else(|| "yttrium-poly".to_string()),
            "cli".to_string(),
            model.to_string_lossy().into_owned(),
            o.default_ctx,
        )
    } else {
        bail!("either --profile or --model must be provided");
    };

    if let Some(model) = o.model_path {
        profile.gguf_path = model.to_string_lossy().into_owned();
    }
    if let Some(a) = o.alias {
        profile.id = a;
    }
    if let Some(c) = o.ctx {
        profile.context_size = c;
    }
    if let Some(k) = o.kv {
        profile.kv_mode = k.into();
    }
    if let Some(d) = o.drafting {
        profile.drafting = d.into();
    }
    if let Some(ple) = o.ple {
        profile.ple_mode = ple.into();
    }
    if let Some(rm) = o.ram_experts_mib {
        profile.ram_experts_mib = Some(rm);
    }
    if let Some(ef) = o.effort {
        profile.reasoning_effort = ef.into();
    }

    let resolved_model = PathBuf::from(&profile.gguf_path);
    Ok((profile, resolved_model))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Probe { gpu, bench, json } => {
            let hw = probe_hardware(gpu, bench)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&hw)?);
            } else {
                println!("GPU: {} ({})", hw.gpu.name, hw.gpu.arch_tag());
                println!(
                    "  VRAM: {} MiB free / {} MiB total | Driver: {}",
                    hw.gpu.vram_free_mib, hw.gpu.vram_total_mib, hw.gpu.driver_version
                );
                println!(
                    "  PCIe: Gen {} x{} (~{:.1} GB/s) [max Gen {} x{}]",
                    hw.gpu.pcie_link.generation,
                    hw.gpu.pcie_link.width,
                    hw.gpu.pcie_link.theoretical_gb_s(),
                    hw.gpu.pcie_max_link.generation,
                    hw.gpu.pcie_max_link.width
                );
                println!("CPU: {}", hw.cpu.brand);
                println!(
                    "  Cores: {} physical ({} P / {} E), {} logical | AVX2: {} | AVX-512: {}",
                    hw.cpu.physical_cores,
                    hw.cpu.p_core_count,
                    hw.cpu.e_core_count,
                    hw.cpu.logical_processors,
                    hw.cpu.has_avx2,
                    hw.cpu.has_avx512
                );
                println!(
                    "RAM: {} MiB available / {} MiB total (commit: {} / {} MiB)",
                    hw.memory.ram_available_mib,
                    hw.memory.ram_total_mib,
                    hw.memory.commit_used_mib,
                    hw.memory.commit_limit_mib
                );
                if let Some(bw) = hw.measured_ram_bw_gb_s {
                    println!("  Measured RAM read bandwidth: {:.1} GB/s", bw);
                }
            }
        }
        Commands::Inspect { target, json } => {
            let map = inspect_gguf_file(&target)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&map)?);
            } else {
                println!(
                    "Model: {} ({} shard(s))",
                    map.primary_path.display(),
                    map.shards.len()
                );
                println!(
                    "  Architecture: {} ({:?}) | PolyStrata strata-poly supported: {}",
                    map.arch_name,
                    map.classification,
                    if is_polystrata_supported_arch(&map.arch_name) {
                        "yes"
                    } else {
                        "NO"
                    }
                );
                println!(
                    "  Layers: {} | Experts: {} ({} active) | Has MTP head: {}",
                    map.layer_count, map.expert_count, map.active_experts, map.has_mtp_head
                );
                println!(
                    "  Attention: head_count_kv={}, key_len={}, value_len={}, max_ctx={}",
                    map.head_count_kv, map.key_length, map.value_length, map.max_context_length
                );
                println!(
                    "  Total size: {:.2} GiB | Trunk: {} MiB | Shared exp: {} MiB | Output/Embed: {} MiB",
                    map.total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    map.total_trunk_bytes / (1024 * 1024),
                    map.total_shared_expert_bytes / (1024 * 1024),
                    map.total_output_embed_bytes / (1024 * 1024)
                );
                println!(
                    "  Routed experts: {} MiB | PLE table: {} MiB | MTP: {} MiB | Tensors: {}",
                    map.total_routed_expert_bytes / (1024 * 1024),
                    map.total_ple_bytes / (1024 * 1024),
                    map.total_mtp_bytes / (1024 * 1024),
                    map.tensors.len()
                );
            }
        }
        Commands::Plan {
            profile,
            model,
            gpu,
            ctx,
            kv,
            drafting,
            ple,
            ram_experts_mib,
            effort,
            json,
        } => {
            let (mut prof, resolved_model) = build_profile(ProfileOverrides {
                profile_path: profile,
                model_path: model,
                alias: None,
                ctx,
                kv,
                drafting,
                ple,
                ram_experts_mib,
                effort,
                default_ctx: 98_304,
            })?;
            let hw = probe_hardware(gpu, false)?;
            let gguf = inspect_gguf_file(&resolved_model)?;
            if prof.name == "cli" {
                prof.name = gguf.arch_name.clone();
            }

            let plan = plan_execution(&hw, &gguf, &prof)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                let b = &plan.vram_breakdown;
                println!(
                    "PolyStrata Execution Plan (arch={}, ctx={}, KV={})",
                    plan.arch_name,
                    plan.context_size,
                    plan.resolved_kv_mode.label()
                );
                println!(
                    "  VRAM Pool: {} (reserve {} MiB) | Est. GPU Experts: ~{} / {} ({} MiB)",
                    plan.vram_pool,
                    plan.vram_reserve_mib,
                    plan.estimated_gpu_experts,
                    plan.total_experts,
                    b.estimated_expert_cache_mib
                );
                println!(
                    "  Drafting: {:?} (q4_head={}, leviathan={}) | Weights: native GGUF | PLE: {:?}",
                    plan.resolved_drafting,
                    plan.draft_head_q4,
                    plan.resolved_drafting != DraftingMode::Off,
                    plan.resolved_ple_mode
                );
                println!(
                    "  Routing: exact (all experts) | CPU threads: {} | RAM experts: {:?}",
                    plan.cpu_threads, plan.resolved_ram_experts_mib
                );
                println!(
                    "  VRAM estimate: {} MiB total (dense {}, out/emb {}, kv {}, draft {}, scratch {}, experts {})",
                    b.total_mib,
                    b.dense_trunk_mib,
                    b.output_embed_mib,
                    b.kv_cache_mib,
                    b.draft_overhead_mib,
                    b.runtime_scratch_mib,
                    b.estimated_expert_cache_mib
                );
                println!(
                    "  RAM estimate: {} MiB (cold experts {}, PLE {}, pinned KV {})",
                    plan.estimated_ram_mib,
                    plan.ram_cold_experts_mib,
                    plan.ram_ple_mib,
                    plan.ram_kv_pinned_mib
                );
                for adv in &plan.advisories {
                    println!("  Advisory: {adv}");
                }
                let rt = PolyStrataRuntime::discover(None).ok();
                let args = plan.to_engine_args(
                    &resolved_model.to_string_lossy(),
                    rt.as_ref()
                        .and_then(|r| r.default_expert_profile.as_deref()),
                    rt.as_ref().and_then(|r| r.default_draft_vocab.as_deref()),
                );
                println!("  strata-poly args: {}", args.join(" "));
            }
        }
        Commands::Serve {
            profile,
            model,
            worker,
            alias,
            gpu,
            ctx,
            kv,
            drafting,
            ple,
            ram_experts_mib,
            effort,
            mmproj,
            worker_port,
            openai_port,
            anthropic_port,
            control_port,
            keystore,
            worker_log,
            print_keys,
        } => {
            let (prof, resolved_model) = build_profile(ProfileOverrides {
                profile_path: profile,
                model_path: model,
                alias,
                ctx,
                kv,
                drafting,
                ple,
                ram_experts_mib,
                effort,
                default_ctx: 98_304,
            })?;
            let runtime = PolyStrataRuntime::discover(worker.as_deref())?;
            let hw = probe_hardware(gpu, false)?;
            let gguf = inspect_gguf_file(&resolved_model)?;
            let plan = plan_execution(&hw, &gguf, &prof)?;
            let internal_key = generate_api_key("sk-yt-int-")?;
            let model_alias = prof.id.clone();

            let ks_path =
                keystore.unwrap_or_else(|| default_app_data_dir().join("yttrium-endpoints.json"));
            let ks = KeyStore::load_or_create(&ks_path, openai_port, anthropic_port, &model_alias)?;
            let eff_mmproj = mmproj.or_else(|| {
                prof.mmproj_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });

            let worker_cfg = WorkerConfig {
                runtime,
                model_path: resolved_model,
                model_alias: model_alias.clone(),
                display_name: prof.name.clone(),
                loopback_port: worker_port,
                gpu_index: gpu,
                mmproj_path: eff_mmproj,
                mmproj_cpu_only: prof.mmproj_cpu_only,
                internal_api_key: internal_key.clone(),
                log_path: worker_log,
                plan: plan.clone(),
            };

            let mut managed =
                ManagedWorker::spawn(&worker_cfg, &gguf, Duration::from_secs(180)).await?;
            let counters = GatewayCounters::default();
            let alloc_seed = PlanAllocationSeed {
                dense_trunk_mib: plan.vram_breakdown.dense_trunk_mib,
                output_embed_mib: plan.vram_breakdown.output_embed_mib,
                estimated_expert_cache_mib: plan.vram_breakdown.estimated_expert_cache_mib,
                kv_cache_mib: plan.vram_breakdown.kv_cache_mib,
                draft_overhead_mib: plan.vram_breakdown.draft_overhead_mib,
                vram_reserve_mib: plan.vram_reserve_mib,
                ram_cold_experts_mib: plan.ram_cold_experts_mib,
                ram_ple_mib: plan.ram_ple_mib,
                ram_kv_pinned_mib: plan.ram_kv_pinned_mib,
                total_experts: plan.total_experts,
            };
            let plan_json = serde_json::to_value(&plan).ok();
            let telemetry = TelemetryHub::new(1500);
            let collector = telemetry.spawn_collector(CollectorConfig {
                gpu_index: gpu,
                vram_total_mib: hw.gpu.vram_total_mib,
                worker_base_url: managed.base_url(),
                worker_api_key: internal_key.clone(),
                context_limit: plan.context_size,
                kv_mode: plan.resolved_kv_mode,
                drafting_mode: plan.resolved_drafting,
                interval_ms: 200,
                gateway_stats: GatewayStats {
                    openai_listening: true,
                    openai_port,
                    anthropic_listening: true,
                    anthropic_port,
                    total_requests: 0,
                    active_requests: 0,
                },
                allocation_seed: Some(alloc_seed),
                gateway_counters: Some(counters.clone()),
            });

            let servers = GatewayServers::start(
                &ks,
                control_port,
                managed.base_url(),
                internal_key,
                hw,
                telemetry,
                plan_json,
                counters,
            )
            .await?;

            let oai_public = ks.openai_cfg.effective_model_id();
            let ant_public = ks.anthropic_cfg.effective_model_id();
            println!("Yttrium (PolyStrata) is ready:");
            if oai_public == model_alias {
                println!(
                    "  OpenAI API:    http://127.0.0.1:{openai_port}/v1 (model: {oai_public})"
                );
            } else {
                println!(
                    "  OpenAI API:    http://127.0.0.1:{openai_port}/v1 (model: {oai_public}, loaded: {model_alias})"
                );
            }
            if ant_public == model_alias {
                println!(
                    "  Anthropic API: http://127.0.0.1:{anthropic_port} (model: {ant_public})"
                );
            } else {
                println!(
                    "  Anthropic API: http://127.0.0.1:{anthropic_port} (model: {ant_public}, loaded: {model_alias})"
                );
            }
            println!("  Control/SSE:   http://127.0.0.1:{control_port}/api/v1/telemetry/stream");
            println!("  PolyStrata:    {}", managed.base_url());
            if print_keys {
                println!("  OpenAI Key:    {}", ks.openai_key);
                println!("  Anthropic Key: {}", ks.anthropic_key);
            }
            println!("Press Ctrl+C to stop cleanly.");

            tokio::signal::ctrl_c().await?;
            println!("Shutting down Yttrium (PolyStrata)...");
            collector.abort();
            servers.stop().await;
            managed.stop();
        }
        Commands::Bench {
            profile,
            model,
            matrix,
            worker,
            gpu,
            ctx,
            mmproj,
            worker_port,
            out_json,
            out_md,
        } => {
            let (prof, resolved_model) = build_profile(ProfileOverrides {
                profile_path: profile,
                model_path: model,
                alias: None,
                ctx: Some(ctx),
                kv: None,
                drafting: None,
                ple: None,
                ram_experts_mib: None,
                effort: None,
                default_ctx: ctx,
            })?;
            let runtime = PolyStrataRuntime::discover(worker.as_deref())?;
            let variants = match matrix {
                MatrixArg::PolyRtx8gb => poly_rtx8gb_matrix(ctx),
                MatrixArg::Quick => quick_matrix(ctx),
            };
            let eff_mmproj = mmproj.or_else(|| {
                prof.mmproj_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });

            let bench_cfg = BenchConfig {
                runtime,
                model_path: resolved_model,
                gpu_index: gpu,
                worker_port,
                mmproj_path: eff_mmproj,
                mmproj_cpu_only: prof.mmproj_cpu_only,
                max_tokens: 128,
                request_timeout_secs: 180,
                startup_timeout_secs: 180,
                variants,
            };

            let report = run_bench_suite(&bench_cfg).await?;
            let md = format_markdown_report(&report);
            println!("{md}");

            if let Some(jp) = out_json {
                if let Some(parent) = jp.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&jp, serde_json::to_string_pretty(&report)?)?;
                println!("Saved JSON report: {}", jp.display());
            }
            if let Some(mp) = out_md {
                if let Some(parent) = mp.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&mp, &md)?;
                println!("Saved Markdown report: {}", mp.display());
            }
        }
        Commands::Setup { dir } => {
            let target = dir.unwrap_or_else(default_app_data_dir);
            println!(
                "Installing PolyStrata runtime into {} ...",
                target.display()
            );
            println!(
                "Third-party components: PolyStrata (MIT), portable CPython (PSF-2.0), and NVIDIA CUDA 13 runtime wheels from PyPI (subject to the NVIDIA CUDA Toolkit EULA)."
            );
            let mut last_step = usize::MAX;
            let rt = install_polystrata_runtime(&target, |p| {
                if p.step_index != last_step {
                    last_step = p.step_index;
                    println!(
                        "[{}/{}] {} — {}",
                        (p.step_index + 1).min(p.step_count),
                        p.step_count,
                        p.step_label,
                        p.detail
                    );
                }
            })
            .await?;
            println!("PolyStrata runtime ready:");
            println!("  Engine:   {}", rt.engine_binary.display());
            println!("  Terminal: {}", rt.terminal_dir.display());
            println!("  Python:   {}", rt.python_exe.display());
        }
        Commands::Download {
            repo,
            revision,
            filter,
            dir,
            gpu,
            check_only,
            hf_token,
        } => {
            let target_dir = dir.unwrap_or_else(default_models_dir);
            let hw = probe_hardware(gpu, false)?;
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(7200))
                .build()?;
            let mut files =
                fetch_hf_gguf_files(&client, &repo, &revision, hf_token.as_deref()).await?;
            if let Some(ref f) = filter {
                let needle = f.to_ascii_lowercase();
                files.retain(|item| item.path.to_ascii_lowercase().contains(&needle));
            }
            if files.is_empty() {
                bail!("no matching GGUF files found in {repo} (rev {revision})");
            }
            let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
            println!(
                "Found {} GGUF file(s) in {} ({:.2} GiB total):",
                files.len(),
                repo,
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            for f in &files {
                println!(
                    "  - {} ({:.2} GiB)",
                    f.path,
                    f.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }

            let primary = files
                .iter()
                .find(|f| {
                    let p = f.path.to_ascii_lowercase();
                    !p.contains("mmproj") && !p.contains("lora") && !p.contains("mtp")
                })
                .unwrap_or(&files[0]);
            let fit = check_remote_fit(
                &client,
                &primary.download_url,
                total_bytes,
                &hw,
                hf_token.as_deref(),
            )
            .await?;
            println!(
                "Pre-download PolyStrata Fit Check: arch={} ({:?}) | supported={} | layers={} | experts={} ({} active) | fits_ram={}",
                fit.arch_name,
                fit.classification,
                fit.polystrata_supported,
                fit.layer_count,
                fit.expert_count,
                fit.active_experts,
                fit.fits_ram
            );
            for adv in &fit.advisories {
                println!("  Advisory: {adv}");
            }
            if !fit.polystrata_supported {
                bail!(
                    "Refusing download: '{}' ({:?}) is not accepted by PolyStrata strata-poly. {}",
                    fit.arch_name,
                    fit.classification,
                    fit.advisories.join(" ")
                );
            }
            if check_only {
                return Ok(());
            }

            for file in &files {
                let dest = target_dir.join(&file.path);
                println!("Downloading {} -> {} ...", file.path, dest.display());
                let res = download_file_resumable(
                    &client,
                    &file.download_url,
                    &dest,
                    file.sha256.as_deref(),
                    hf_token.as_deref(),
                    |_| {},
                )
                .await?;
                println!(
                    "  Done: {:.2} MiB | sha256={} (verified={})",
                    res.bytes_total as f64 / (1024.0 * 1024.0),
                    &res.sha256[..12],
                    res.verified
                );
            }
        }
    }
    Ok(())
}
