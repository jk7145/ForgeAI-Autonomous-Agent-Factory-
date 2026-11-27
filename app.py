"""
ForgeAI – Streamlit Web UI (Stretch Goal)
Two-panel app:
  Tab 1: Factory — run the full pipeline with file uploads
  Tab 2: Chat — load a produced agent and chat with it
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="ForgeAI — Agent Factory",
    page_icon="⚙️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #0096C7; }
    .sub-header { font-size: 1.1rem; color: #666; margin-bottom: 2rem; }
    .metric-box { background: #f0f9ff; border-radius: 8px; padding: 1rem; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">⚙️ ForgeAI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">The Agent That Builds Agents — OceanAI Campus Recruitment</div>',
    unsafe_allow_html=True,
)


# ─── Sidebar: LLM Config ─────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ LLM Configuration")

    # Read from environment — on Render these come from the dashboard env vars
    _default_url   = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    _default_key   = os.getenv("OPENAI_API_KEY",  "ollama")
    _default_model = os.getenv("MODEL_NAME",       "qwen2.5:3b")

    base_url   = st.text_input("API Base URL",  value=_default_url)
    api_key    = st.text_input("API Key",        value=_default_key,   type="password")
    model_name = st.text_input("Model Name",     value=_default_model)
    max_iter   = st.slider("Max Optimization Iterations", 1, 3, 2)
    unattended = st.checkbox("Unattended mode (skip clarifying questions)", value=True)

    if st.button("💾 Save Config"):
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_API_KEY"]  = api_key
        os.environ["MODEL_NAME"]      = model_name
        st.success("Config saved!")

    # Show active values so you can see what Render injected
    with st.expander("Active environment values"):
        st.code(
            f"OPENAI_BASE_URL = {os.getenv('OPENAI_BASE_URL', '(not set)')}\n"
            f"MODEL_NAME      = {os.getenv('MODEL_NAME',       '(not set)')}\n"
            f"OPENAI_API_KEY  = {'(set)' if os.getenv('OPENAI_API_KEY') else '(not set)'}",
            language="text",
        )

    st.markdown("---")
    st.markdown("**Local Ollama:**")
    st.code("ollama pull qwen2.5:3b\nollama serve", language="bash")
    st.markdown("**Groq (free, cloud):**")
    st.code(
        "OPENAI_BASE_URL = https://api.groq.com/openai/v1\n"
        "MODEL_NAME      = llama-3.1-8b-instant\n"
        "OPENAI_API_KEY  = your_groq_key",
        language="text",
    )


# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab_factory, tab_chat, tab_runs = st.tabs(["🏭 Factory", "💬 Chat", "📋 Runs"])


# ─── Tab 1: Factory ───────────────────────────────────────────────────────────

with tab_factory:
    st.header("Build a New Agent")

    col1, col2 = st.columns([1, 1])

    with col1:
        brief = st.text_area(
            "One-paragraph Brief",
            height=120,
            placeholder=(
                "Example: I need an assistant that answers HR policy questions "
                "for shore staff, covering leave entitlements, benefits, and "
                "code of conduct. It should refuse legal or medical advice."
            ),
        )

    with col2:
        st.markdown("**Upload Documents**")
        uploaded_files = st.file_uploader(
            "Upload PDF, CSV, TXT, or MD files",
            accept_multiple_files=True,
            type=["pdf", "csv", "txt", "md"],
        )
        st.caption("Or use demo data:")
        use_demo = st.selectbox("Demo dataset", ["none", "hr_policy", "ship_spares"])

    run_id_input = st.text_input("Run ID (optional)", placeholder="auto-generated if blank")
    tournament_mode = st.checkbox("Enable Prompt Tournament (stretch goal)")

    if st.button("🚀 Run Factory", type="primary", disabled=not brief):
        if not uploaded_files and use_demo == "none":
            st.error("Please upload documents or select a demo dataset.")
        else:
            # Prep document folder
            tmp_dir = tempfile.mkdtemp(prefix="forgeai_docs_")
            try:
                if use_demo != "none":
                    demo_src = Path("demo_data") / use_demo
                    if demo_src.exists():
                        for f in demo_src.iterdir():
                            shutil.copy2(f, tmp_dir)
                        st.info(f"Using demo dataset: {use_demo} ({len(list(Path(tmp_dir).iterdir()))} files)")
                    else:
                        st.warning(f"Demo data not found at {demo_src}. Run: python scripts/generate_demo_data.py --offline")

                for uf in (uploaded_files or []):
                    dest = Path(tmp_dir) / uf.name
                    dest.write_bytes(uf.getvalue())

                # Set env
                os.environ["OPENAI_BASE_URL"] = base_url
                os.environ["OPENAI_API_KEY"] = api_key
                os.environ["MODEL_NAME"] = model_name

                from forgeai.config import BudgetTracker, Config
                from forgeai.ingestion import load_folder
                from forgeai.llm import LLMClient
                from forgeai.pipeline.eval_gen import run_eval_generator
                from forgeai.pipeline.generator import run_generator
                from forgeai.pipeline.intake import run_intake
                from forgeai.pipeline.judge import run_judge
                from forgeai.pipeline.optimizer import run_optimizer
                from forgeai.pipeline.reporter import generate_report
                from forgeai.rag import RAGIndex, RetrievalConfig

                import uuid
                from datetime import datetime

                rid = run_id_input.strip() or f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                run_dir = Path("runs") / rid
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

                _cfg = Config()
                _cfg.openai_base_url = base_url
                _cfg.openai_api_key = api_key
                _cfg.model_name = model_name
                _cfg.max_iterations = max_iter

                budget = BudgetTracker(_cfg)
                llm = LLMClient(_cfg, budget)

                progress = st.progress(0, text="Loading documents...")
                status = st.empty()

                # Stage 1
                status.info("📋 Stage 1: Intake Interviewer...")
                docs = load_folder(tmp_dir)
                requirements = run_intake(brief, docs, llm, unattended=True, output_path=run_dir / "requirements.json")
                progress.progress(15, text="Stage 2: Groundability check...")

                st.success(f"✓ Requirements: domain={requirements.domain}, groundability={requirements.groundability_assessment.groundability_verdict}")

                # Stage 3
                status.info("🔧 Stage 3: Agent Generator...")
                agent_def = run_generator(requirements, docs, llm, output_path=run_dir / "agent_definition_v1.json", prompt_tournament=tournament_mode)
                progress.progress(30, text="Stage 3: Agent generated...")
                st.success(f"✓ Agent: {agent_def.agent_name}, tools: {agent_def.selected_tools}")

                # Build RAG
                status.info("🔍 Building RAG index...")
                rag_config = RetrievalConfig(
                    chunk_size=agent_def.retrieval_config.chunk_size,
                    chunk_overlap=agent_def.retrieval_config.chunk_overlap,
                    top_k=agent_def.retrieval_config.top_k,
                )
                rag_index = RAGIndex(rag_config).build(docs)
                progress.progress(40)

                # Stage 4
                status.info("🧪 Stage 4: Generating eval set...")
                eval_set = run_eval_generator(agent_def, requirements, docs, llm, output_path=run_dir / "eval_set.json")
                progress.progress(55, text=f"Eval set: {len(eval_set.cases)} cases")
                st.success(f"✓ Eval set: {len(eval_set.cases)} test cases")

                # Stage 5-6: Loop
                eval_reports = []
                opt_logs = []
                current_agent = agent_def

                for iteration in range(max_iter + 1):
                    pct = 55 + int(35 * (iteration / (max_iter + 1)))
                    status.info(f"⚖️ Stage 5: Judging (iteration {iteration})...")
                    progress.progress(pct)

                    if iteration > 0:
                        rag_config = RetrievalConfig(
                            chunk_size=current_agent.retrieval_config.chunk_size,
                            chunk_overlap=current_agent.retrieval_config.chunk_overlap,
                            top_k=current_agent.retrieval_config.top_k,
                        )
                        rag_index = RAGIndex(rag_config).build(docs)

                    report = run_judge(eval_set, current_agent, rag_index, llm, iteration=iteration, output_path=run_dir / f"eval_report_iter{iteration}.json")
                    eval_reports.append(report)

                    if report.pass_rate >= 1.0 or iteration == max_iter:
                        break

                    status.info(f"🔄 Stage 6: Optimizing (iteration {iteration+1})...")
                    budget.increment_iteration()
                    updated_agent, opt_log = run_optimizer(current_agent, eval_set, report, llm, iteration=iteration+1, max_iterations=max_iter, output_dir=run_dir)
                    opt_logs.append(opt_log)
                    current_agent = updated_agent

                for i, ol in enumerate(opt_logs):
                    if i + 1 < len(eval_reports):
                        ol.score_after = eval_reports[i+1].avg_score
                        ol.pass_rate_after = eval_reports[i+1].pass_rate

                # Stage 7
                status.info("📊 Stage 7: Generating report...")
                generate_report(rid, current_agent, run_dir / "requirements.json", eval_reports, opt_logs, budget, run_dir)
                progress.progress(100, text="Done!")
                status.success(f"✅ ForgeAI complete! Run saved to: runs/{rid}/")

                final = eval_reports[-1]
                c1, c2, c3 = st.columns(3)
                c1.metric("Final Pass Rate", f"{final.pass_rate:.0%}")
                c2.metric("Avg Score", f"{final.avg_score:.2f}")
                c3.metric("Tokens Used", f"{budget.total_tokens:,}")

                report_path = run_dir / "quality_report.md"
                if report_path.exists():
                    st.markdown("### Quality Report")
                    st.markdown(report_path.read_text(encoding="utf-8"))

                st.session_state["last_run_id"] = rid
                st.session_state["last_run_dir"] = str(run_dir)
                st.session_state["last_docs_folder"] = tmp_dir

            except Exception as e:
                st.error(f"Factory error: {e}")
                import traceback
                st.code(traceback.format_exc())


# ─── Tab 2: Chat ──────────────────────────────────────────────────────────────

with tab_chat:
    st.header("Chat with an Agent")

    col1, col2 = st.columns([2, 1])
    with col1:
        def_file = st.text_input(
            "Agent definition file",
            value=st.session_state.get("last_run_dir", "") + "/agent_definition_final.json"
            if st.session_state.get("last_run_dir") else "",
            placeholder="runs/my_run/agent_definition_final.json",
        )
    with col2:
        docs_folder_chat = st.text_input(
            "Documents folder",
            value=st.session_state.get("last_docs_folder", ""),
            placeholder="demo_data/hr_policy",
        )

    if "chat_runner" not in st.session_state:
        st.session_state.chat_runner = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_load, col_clear = st.columns([1, 5])
    with col_load:
        if st.button("Load Agent"):
            if def_file and docs_folder_chat and Path(def_file).exists():
                try:
                    from forgeai.runtime.agent_runner import AgentRunner
                    from forgeai.llm import LLMClient
                    from forgeai.config import Config, BudgetTracker
                    # Build config from sidebar values, not from stale singleton
                    _chat_cfg = Config()
                    _chat_cfg.openai_base_url = base_url
                    _chat_cfg.openai_api_key = api_key
                    _chat_cfg.model_name = model_name
                    llm = LLMClient(_chat_cfg, BudgetTracker(_chat_cfg))
                    st.session_state.chat_runner = AgentRunner.from_definition_file(def_file, docs_folder_chat, llm)
                    st.session_state.chat_history = []
                    st.success(f"✓ Loaded: {st.session_state.chat_runner.agent_def.agent_name}")
                except Exception as e:
                    st.error(f"Failed to load agent: {e}")
            else:
                st.warning("Provide valid definition file and docs folder paths.")
    with col_clear:
        if st.button("Clear History") and st.session_state.chat_runner:
            st.session_state.chat_runner.reset()
            st.session_state.chat_history = []

    # Chat display
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question..."):
        if st.session_state.chat_runner is None:
            st.warning("Load an agent first.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.chat_runner.chat(prompt)
                    except Exception as e:
                        response = f"Error: {e}"
                st.markdown(response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})


# ─── Tab 3: Runs ──────────────────────────────────────────────────────────────

with tab_runs:
    st.header("Previous Runs")

    runs_dir = Path("runs")
    if not runs_dir.exists() or not any(runs_dir.iterdir()):
        st.info("No runs yet. Build an agent to see artifacts here.")
    else:
        run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)

        selected_run = st.selectbox("Select run", [d.name for d in run_dirs])
        if selected_run:
            run_path = runs_dir / selected_run

            files = sorted(run_path.iterdir())
            st.markdown(f"**{len(files)} artifacts in `runs/{selected_run}/`**")

            tabs = st.tabs(["Report", "Scorecard", "Agent Definition", "Eval Set", "Files"])

            with tabs[0]:
                rp = run_path / "quality_report.md"
                if rp.exists():
                    st.markdown(rp.read_text(encoding="utf-8"))
                else:
                    st.info("Report not generated yet.")

            with tabs[1]:
                sp = run_path / "scorecard.json"
                if sp.exists():
                    sc = json.loads(sp.read_text(encoding="utf-8"))
                    st.json(sc)
                else:
                    st.info("Scorecard not found.")

            with tabs[2]:
                ap = run_path / "agent_definition_final.json"
                if not ap.exists():
                    ap = run_path / "agent_definition_v1.json"
                if ap.exists():
                    ad = json.loads(ap.read_text(encoding="utf-8"))
                    st.text_area("System Prompt", ad.get("system_prompt", ""), height=200)
                    st.json({k: v for k, v in ad.items() if k != "system_prompt"})
                else:
                    st.info("Agent definition not found.")

            with tabs[3]:
                ep = run_path / "eval_set.json"
                if ep.exists():
                    es = json.loads(ep.read_text(encoding="utf-8"))
                    cases = es.get("cases", es if isinstance(es, list) else [])
                    st.write(f"{len(cases)} test cases")
                    for c in cases[:5]:
                        q = c.get('question', '')
                        q_short = q[:80] + '...' if len(q) > 80 else q
                        st.markdown(
                            f"**[{c.get('case_id')}]** [{c.get('category')}] "
                            f"{q_short} "
                            f"→ _{c.get('expected_behavior')}_"
                        )
                    if len(cases) > 5:
                        st.caption(f"... and {len(cases) - 5} more")
                else:
                    st.info("Eval set not found.")

            with tabs[4]:
                for f in files:
                    st.write(f"📄 {f.name} ({f.stat().st_size:,} bytes)")
