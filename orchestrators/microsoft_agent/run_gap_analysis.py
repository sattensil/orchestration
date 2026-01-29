#!/usr/bin/env python3
"""
Microsoft Agent Framework Research Gap Analysis
Migrated from AutoGen implementation
Fetches agent configs from LaunchDarkly once and tracks metrics
"""

import json
import argparse
import sys
import os
import time
import asyncio
import requests
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Load environment variables
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'shared'))
sys.path.insert(0, str(project_root / 'shared' / 'tools'))

from dotenv import load_dotenv
load_dotenv(project_root / '.env')

# LaunchDarkly imports
from ldai.client import AIAgentConfigDefault
from ldai.tracker import TokenUsage

# Microsoft Agent Framework imports
try:
    from agent_framework import (
        ChatAgent,
        OpenAIChatClient,
        AgentThread,
        tool,
        Workflow,
        CheckpointManager
    )
except ImportError:
    # Fallback imports for testing without actual package
    print("Warning: agent_framework not installed, using mock imports")
    class ChatAgent:
        def __init__(self, *args, **kwargs):
            self.name = kwargs.get('name')
            self.chat_client = kwargs.get('chat_client')
            self.tools = kwargs.get('tools', [])
            self.instructions = kwargs.get('instructions')

    class OpenAIChatClient:
        def __init__(self, *args, **kwargs):
            self.model_id = kwargs.get('model_id')

    class AgentThread:
        def __init__(self):
            self.messages = []

    class Workflow:
        def __init__(self, *args, **kwargs):
            self.agents = kwargs.get('agents', [])

    class CheckpointManager:
        def __init__(self):
            pass

    def tool(func):
        return func

# Shared imports
from shared.metadata import create_execution_metadata, AgentConfig
from shared.launchdarkly import init_launchdarkly_clients, fetch_agent_configs_from_api, create_context, build_agent_requests
from shared.pricing import PRICING, calculate_cost
from shared.prompt import build_paper_prompt
from shared.metrics import track_generation_metrics, track_token_metrics, track_cost_metric
from factory import get_tool

# Configuration constants
TRANSFER_TOOL_PREFIX = os.getenv('TRANSFER_TOOL_PREFIX', 'transfer_to_')
HANDOFF_PATTERNS = ['transfer_to_', 'handoff_to_', 'route_to_']  # Supported patterns for detecting handoffs


def extract_usage_tokens(usage) -> Tuple[int, int]:
    """Extract input and output tokens from various usage formats."""
    if usage is None:
        return 0, 0

    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0)
        completion = usage.get("completion_tokens", 0) or usage.get("output_tokens", 0)
        return int(prompt), int(completion)

    # Handle object attributes
    prompt = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0)
    completion = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0)
    return int(prompt or 0), int(completion or 0)


class AgentWorkflow:
    """Workflow-based orchestration for Microsoft Agent Framework."""

    def __init__(self, agents: List[ChatAgent], entry_point: str):
        """Initialize workflow with agents and entry point."""
        self.agents = {agent.name: agent for agent in agents}
        self.entry_point = entry_point
        self.thread = AgentThread()
        self.checkpoint_manager = CheckpointManager()

    async def run(self, prompt: str, max_iterations: int = 100) -> Dict[str, Any]:
        """Run the workflow with the given prompt."""
        current_agent_name = self.entry_point
        iteration = 0
        messages = []
        agent_metrics = {name: {
            'input_tokens': 0,
            'output_tokens': 0,
            'total_tokens': 0,
            'message_count': 0,
            'duration': 0.0,
            'time_to_first_token': None,
            'first_response_time': None
        } for name in self.agents.keys()}

        # Add initial prompt to thread
        self.thread.messages.append({
            'role': 'user',
            'content': prompt
        })

        start_time = time.time()

        while iteration < max_iterations:
            iteration += 1

            # Get current agent
            current_agent = self.agents.get(current_agent_name)
            if not current_agent:
                print(f"Agent not found: {current_agent_name}")
                break

            # Run agent with thread context
            agent_start = time.time()
            try:
                # Run agent and get response
                response = await current_agent.run(self.thread)

                # Update metrics
                agent_metrics[current_agent_name]['message_count'] += 1
                agent_metrics[current_agent_name]['duration'] += time.time() - agent_start

                # Extract usage if available
                if hasattr(response, 'usage'):
                    input_tokens, output_tokens = extract_usage_tokens(response.usage)
                    agent_metrics[current_agent_name]['input_tokens'] += input_tokens
                    agent_metrics[current_agent_name]['output_tokens'] += output_tokens
                    agent_metrics[current_agent_name]['total_tokens'] += (input_tokens + output_tokens)

                # Track time to first token
                if agent_metrics[current_agent_name]['first_response_time'] is None:
                    agent_metrics[current_agent_name]['first_response_time'] = time.time()
                    agent_metrics[current_agent_name]['time_to_first_token'] = time.time() - start_time

                # Add response to thread
                self.thread.messages.append({
                    'role': 'assistant',
                    'name': current_agent_name,
                    'content': response.content if hasattr(response, 'content') else str(response)
                })

                messages.append({
                    'agent': current_agent_name,
                    'content': response.content if hasattr(response, 'content') else str(response),
                    'iteration': iteration
                })

                # Check for termination
                if hasattr(response, 'content') and 'TERMINATE' in str(response.content):
                    print(f"Workflow terminated by {current_agent_name}")
                    break

                # Check for handoff
                handoff_detected = False
                if hasattr(response, 'tool_calls'):
                    for tool_call in response.tool_calls:
                        # Check for transfer/handoff tool patterns
                        # Use configured patterns for flexibility
                        for pattern in HANDOFF_PATTERNS:
                            if pattern in tool_call.function.name:
                                # Extract target agent name
                                target_agent = tool_call.function.name.replace(pattern, '')
                                if target_agent in self.agents:
                                    print(f"Handoff from {current_agent_name} to {target_agent}")
                                    current_agent_name = target_agent
                                    handoff_detected = True
                                    break
                        if handoff_detected:
                            break

                if not handoff_detected:
                    # No handoff detected, check if we should terminate
                    if iteration > 10 and agent_metrics[current_agent_name]['message_count'] > 3:
                        # Agent seems stuck, terminate
                        print(f"No progress detected, terminating workflow")
                        break

                # Checkpoint periodically
                if iteration % 10 == 0:
                    await self.checkpoint_manager.save(self.thread, agent_metrics)

            except Exception as e:
                print(f"Error running agent {current_agent_name}: {e}")
                break

        total_time = time.time() - start_time

        return {
            'messages': messages,
            'agent_metrics': agent_metrics,
            'total_iterations': iteration,
            'execution_time': total_time,
            'thread': self.thread.messages
        }


async def run_microsoft_agent_workflow(
    prompt: str,
    execution_id: str,
    orchestrator: str = "microsoft_agent"
) -> Dict[str, Any]:
    """
    Main function to run Microsoft Agent Framework workflow with LaunchDarkly integration.

    Returns dict with results, metrics, and metadata.
    """
    print(f"🚀 Starting Microsoft Agent Framework workflow with execution_id: {execution_id}")

    print("🔄 Initializing LaunchDarkly clients...")
    # Initialize LaunchDarkly clients
    ld_client, ai_client = init_launchdarkly_clients()

    print("🔄 Fetching agent configs from LaunchDarkly API...")
    # Fetch agent list from LaunchDarkly API
    items = fetch_agent_configs_from_api()
    print(f"Found {len(items)} AI config(s) in LaunchDarkly")

    # Create THE context - use execution_id as key for proper tracking
    context = create_context(execution_id, orchestrator=orchestrator)

    # Build requests for all agents
    agent_requests, agent_metadata = build_agent_requests(items)

    # Fetch all configs in one call with our context
    fetched_configs = ai_client.agent_configs(agent_requests, context)

    # Process configs and create agents
    agents = []
    agent_dict = {}
    key_to_name = {}
    name_to_key = {}
    enabled_keys = []

    # Get API key (supporting both Anthropic and OpenAI)
    api_key = os.getenv('ANTHROPIC_API_KEY') or os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("Neither ANTHROPIC_API_KEY nor OPENAI_API_KEY found")

    for key, name in agent_metadata.items():
        config = fetched_configs.get(key)

        if not config or not config.enabled:
            print(f"  ⚠️  Skipping disabled agent: {key}")
            continue

        if not config.instructions:
            print(f"  ⚠️  Skipping agent without instructions: {key}")
            continue

        enabled_keys.append(key)

        # Get model info
        model_id = config.model.name if config.model else "claude-sonnet-3-5"

        # Strip provider prefix if present
        if model_id.startswith("anthropic/"):
            model_id = model_id.replace("anthropic/", "")

        # Get tools from config
        config_dict = config.to_dict()
        model_params = config_dict.get('model', {}).get('parameters', {})
        tool_configs = model_params.get('tools', [])

        # Load tools dynamically
        tools = []

        for tool_config in tool_configs:
            tool_name = tool_config.get('name') if isinstance(tool_config, dict) else str(tool_config)

            try:
                tool_func = get_tool('microsoft_agent', tool_name)
                if tool_func:
                    tools.append(tool_func)
                    print(f"    ✓ Loaded tool: {tool_name}")
                else:
                    print(f"    ⚠️  Tool '{tool_name}' not found for {name}")
            except Exception as e:
                print(f"    ⚠️  Could not load tool '{tool_name}': {e}")

        # Create safe agent name identifier
        agent_id = name.replace(' ', '_').replace('-', '_')
        key_to_name[key] = agent_id
        name_to_key[agent_id] = key

        # Store agent info
        agent_dict[key] = {
            'name': name,
            'agent_id': agent_id,
            'model_id': model_id,
            'instructions': config.instructions,
            'tools': tools,
            'tool_names': [getattr(t, '__name__', str(t)) for t in tools]
        }

        print(f"  ✓ Prepared {name} ({key}): {len(tools)} tools, model: {model_id}")

    if not agent_dict:
        raise RuntimeError("No valid agents found")

    # Set entry point to first enabled agent
    entry_point_key = enabled_keys[0]
    entry_point_agent_id = agent_dict[entry_point_key]['agent_id']
    print(f"📍 Entry point set to: {agent_metadata.get(entry_point_key, entry_point_key)}")

    # Create Microsoft Agent Framework agents
    maf_agents = []

    for key, agent_info in agent_dict.items():
        # Create model client - Microsoft Agent Framework uses OpenAIChatClient
        # which can work with both OpenAI and Anthropic models
        client = OpenAIChatClient(
            model_id=agent_info['model_id'],
            api_key=api_key
        )

        # Define transfer tools for handoffs
        transfer_tools = []
        for other_key, other_info in agent_dict.items():
            if other_key != key:  # Don't transfer to self
                # Create a transfer tool function dynamically
                def make_transfer_tool(target_id, target_name):
                    @tool
                    def transfer_tool(reason: str = "") -> str:
                        f"""Transfer to {target_name} agent.

                        Args:
                            reason: Reason for transfer

                        Returns:
                            Transfer confirmation
                        """
                        return f"Transferred to {target_name}"

                    transfer_tool.__name__ = f"{TRANSFER_TOOL_PREFIX}{target_id}"
                    return transfer_tool

                transfer_func = make_transfer_tool(other_info['agent_id'], other_info['name'])
                transfer_tools.append(transfer_func)

        # Create agent with Microsoft Agent Framework
        agent = ChatAgent(
            name=agent_info['agent_id'],
            chat_client=client,
            tools=agent_info['tools'] + transfer_tools,
            instructions=agent_info['instructions'],
            description=agent_info['name']
        )

        maf_agents.append(agent)

    print(f"Created {len(maf_agents)} Microsoft Agent Framework agents")

    # Create workflow
    workflow = AgentWorkflow(
        agents=maf_agents,
        entry_point=entry_point_agent_id
    )

    # Run the workflow
    print("\n🚀 Running Microsoft Agent Framework workflow...")
    start_time = time.time()

    # Run workflow
    result = await workflow.run(
        prompt=prompt,
        max_iterations=100
    )

    execution_time = time.time() - start_time

    # Process results
    messages = result['messages']
    per_agent_metrics = {}

    # Map agent IDs back to keys for metrics
    for agent_id, metrics in result['agent_metrics'].items():
        agent_key = name_to_key.get(agent_id)
        if agent_key:
            per_agent_metrics[agent_key] = metrics

    # Add prompt tokens to entry point if missing
    if entry_point_key in per_agent_metrics and per_agent_metrics[entry_point_key]['input_tokens'] == 0:
        prompt_tokens = int(len(prompt.split()) * 1.3)
        per_agent_metrics[entry_point_key]['input_tokens'] = prompt_tokens
        per_agent_metrics[entry_point_key]['total_tokens'] += prompt_tokens

    # Track metrics to LaunchDarkly
    print("\n📊 Tracking metrics to LaunchDarkly...")

    for key, metrics in per_agent_metrics.items():
        # Skip agents that didn't run
        if metrics['total_tokens'] == 0:
            continue

        # Create context with both orchestrator AND agent
        agent_context = create_context(execution_id, orchestrator=orchestrator, agent=key)

        # Get fresh config and tracker for this specific agent
        fresh_config = ai_client.agent_config(
            key=key,
            context=agent_context,
            default_value=AIAgentConfigDefault(enabled=False)
        )

        # Use the fresh tracker
        tracker = fresh_config.tracker

        # Track tokens
        tracker.track_tokens(TokenUsage(
            input=metrics['input_tokens'],
            output=metrics['output_tokens'],
            total=metrics['total_tokens']
        ))

        # Track duration
        if metrics['duration'] > 0:
            tracker.track_duration(metrics['duration'])

        # Track time to first token
        if metrics['time_to_first_token'] is not None:
            tracker.track_time_to_first_token(metrics['time_to_first_token'])

        # Track success
        tracker.track_success()

        # Get model_id from agent_dict
        model_id = agent_dict.get(key, {}).get('model_id')

        # Track generation metrics
        if metrics['duration'] > 0:
            track_generation_metrics(
                ld_client=ld_client,
                context=agent_context,
                agent_key=key,
                model=model_id,
                duration_ms=metrics['duration'] * 1000,
                orchestrator=orchestrator
            )

        # Track token metrics
        if metrics['total_tokens'] > 0:
            track_token_metrics(
                ld_client=ld_client,
                context=agent_context,
                agent_key=key,
                model=model_id,
                input_tokens=metrics['input_tokens'],
                output_tokens=metrics['output_tokens'],
                orchestrator=orchestrator
            )

        # Calculate and track cost
        if model_id and model_id in PRICING:
            calculated_cost = calculate_cost(model_id, metrics['input_tokens'], metrics['output_tokens'])
            track_cost_metric(
                ld_client=ld_client,
                context=agent_context,
                agent_key=key,
                model=model_id,
                cost=calculated_cost,
                orchestrator=orchestrator
            )

        print(f"  ✓ Tracked {agent_metadata[key]}: {metrics['total_tokens']} tokens, ttft: {metrics['time_to_first_token']:.2f}s" if metrics['time_to_first_token'] else f"  ✓ Tracked {agent_metadata[key]}: {metrics['total_tokens']} tokens")

    # Flush events
    ld_client.flush()

    # Extract final output from messages
    final_output = ""

    # Strategy: Use the last substantial message from any agent
    # This is agent-agnostic and doesn't assume any specific agent names
    for msg in reversed(messages):
        content = msg.get('content', '').strip()
        # Look for substantial content that's not a transfer message
        if content and len(content) > 100:
            if not content.startswith("Transferred to") and not content.startswith("[Function"):
                final_output = content.replace('TERMINATE', '').strip()
                break

    if not final_output:
        final_output = "No analysis output captured. Check transcript for details."

    # Close clients
    ld_client.close()

    # Return results
    return {
        'execution_id': execution_id,
        'execution_time': execution_time,
        'message_count': len(messages),
        'per_agent_metrics': per_agent_metrics,
        'agent_metadata': agent_metadata,
        'agent_dict': agent_dict,
        'final_output': final_output,
        'transcript': result['thread']
    }


def main():
    """Main entry point."""
    print("Starting Microsoft Agent Framework main...")
    parser = argparse.ArgumentParser(description="Run Microsoft Agent Framework gap analysis")
    parser.add_argument("--papers-json", type=str, required=True, help="Path to papers JSON")
    args = parser.parse_args()

    print("╔═══════════════════════════════════════════════════════╗")
    print("║  Research Gap Analysis - Microsoft Agent Framework     ║")
    print("╚═══════════════════════════════════════════════════════╝")
    print()

    # Load papers
    papers_file = Path(args.papers_json)
    if not papers_file.exists():
        print(f"❌ Papers JSON not found: {papers_file}")
        return

    with open(papers_file) as f:
        papers = json.load(f)

    print(f"📚 Loaded {len(papers)} papers\n")

    # Format prompt
    prompt = build_paper_prompt(papers, include_arxiv=False)

    # Generate execution ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    execution_id = f"microsoft-agent-{timestamp}"

    try:
        # Run the workflow
        result = asyncio.run(run_microsoft_agent_workflow(
            prompt=prompt,
            execution_id=execution_id,
            orchestrator="microsoft_agent"
        ))

        print("\n" + "="*60)
        print("✨ Gap analysis complete!")
        print("="*60)

        # Display summary
        total_input = sum(m['input_tokens'] for m in result['per_agent_metrics'].values())
        total_output = sum(m['output_tokens'] for m in result['per_agent_metrics'].values())
        total_tokens = sum(m['total_tokens'] for m in result['per_agent_metrics'].values())

        print(f"\nExecution ID: {result['execution_id']}")
        print(f"Total tokens: {total_tokens:,} (in: {total_input:,}, out: {total_output:,})")
        print(f"Execution time: {result['execution_time']:.2f}s")
        print(f"Messages: {result['message_count']}")

        # Create agent configs for metadata
        agent_configs = []
        for key, info in result['agent_dict'].items():
            name = result['agent_metadata'].get(key, key)
            agent_configs.append(AgentConfig(
                key=key,
                name=name,
                role=name,
                model=info['model_id'],
                provider='anthropic',  # Or detect from model_id
                temperature=0.0,
                tools=info.get('tool_names', []),
                instructions_preview=info['instructions'][:200] if info.get('instructions') else ''
            ))

        # Create execution metadata
        metadata = create_execution_metadata(
            orchestrator_name="Microsoft Agent Framework",
            orchestrator_version="1.0.0",
            execution_time_seconds=result['execution_time'],
            total_iterations=result['message_count'],
            agents=agent_configs,
            input_papers_count=len(papers)
        )

        # Add token counts to metadata
        for agent_key, metrics in result['per_agent_metrics'].items():
            metadata.add_tokens(
                agent_name=result['agent_metadata'].get(agent_key, agent_key),
                tokens=metrics['total_tokens']
            )

        # Save results
        project_root = Path(__file__).parent.parent.parent
        results_dir = project_root / "results" / "microsoft_agent"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Build execution summary
        execution_summary_lines = ["=== AGENT EXECUTION ===", ""]
        for key in result['agent_metadata'].keys():
            name = result['agent_metadata'].get(key, key)
            metrics = result['per_agent_metrics'].get(key, {})
            total_tokens = metrics['total_tokens']
            duration = metrics['duration']
            ran = "yes" if total_tokens > 0 else "no"
            execution_summary_lines.append(
                f"- {name} [{key}]: ran={ran}, tokens={total_tokens}, duration={duration:.2f}s"
            )
        execution_summary = "\n".join(execution_summary_lines)

        # Save report
        report_file = results_dir / f"{timestamp}_{execution_id}_report.txt"
        with open(report_file, 'w') as f:
            f.write(metadata.to_report_section())
            f.write("\n\n")
            f.write(execution_summary)
            f.write("\n\n")
            f.write(result['final_output'])

        print(f"\n📝 Report saved to: {report_file}")

        # Save metadata JSON
        metadata_file = results_dir / f"{timestamp}_{execution_id}_metadata.json"
        with open(metadata_file, 'w') as f:
            f.write(metadata.to_json())

        print(f"📊 Metadata saved to: {metadata_file}")

        # Save transcript
        if result.get('transcript'):
            transcript_file = results_dir / f"{timestamp}_{execution_id}_transcript.json"
            with open(transcript_file, 'w') as f:
                json.dump(result['transcript'], f, indent=2, default=str)
            print(f"🧾 Transcript saved: {transcript_file}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("Microsoft Agent Framework script starting...")
    main()