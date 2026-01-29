# Microsoft Agent Framework Implementation

## Overview

This directory contains the migrated implementation from AutoGen to Microsoft Agent Framework, following the official migration guide from Microsoft.

## Migration Summary

### Key Changes from AutoGen

1. **Package Migration**
   - Replaced `autogen_agentchat` with `agent_framework`
   - Updated all imports to use Microsoft Agent Framework modules

2. **Model Client Updates**
   - Migrated from `AnthropicChatCompletionClient` to `OpenAIChatClient`
   - The OpenAIChatClient in Microsoft Agent Framework supports both OpenAI and Anthropic models

3. **Agent Creation**
   - Replaced `AssistantAgent` with `ChatAgent`
   - Simplified agent configuration with built-in multi-turn support

4. **Orchestration Changes**
   - Replaced event-driven `Swarm` with workflow-based orchestration
   - Implemented `AgentWorkflow` class for graph-based execution
   - Added `AgentThread` for explicit conversation state management
   - Integrated `CheckpointManager` for long-running analyses

5. **Tool Handling**
   - Updated tool factory to support `@tool` decorator from `agent_framework`
   - Maintained compatibility with existing tool definitions
   - Dynamic generation of transfer tools for agent handoffs

6. **Enhanced Features**
   - Added checkpointing for reliability in long-running tasks
   - Improved type safety with Microsoft Agent Framework's strict typing
   - Better streaming support with `run()` and `run_stream()` methods

## File Structure

```
microsoft_agent/
├── README.md                    # This file
└── run_gap_analysis.py         # Main implementation file
```

## Usage

Run the gap analysis with Microsoft Agent Framework:

```bash
python orchestrators/microsoft_agent/run_gap_analysis.py --papers-json path/to/papers.json
```

## Preserved Features

All critical features from the AutoGen implementation have been preserved:

- ✅ LaunchDarkly integration for agent configuration
- ✅ Comprehensive metrics tracking and token counting
- ✅ Cost calculation based on model pricing
- ✅ Detailed transcript generation
- ✅ Report generation with execution metadata
- ✅ Multi-agent coordination with handoffs
- ✅ Dynamic tool loading from shared tools

## Architecture

### Workflow-Based Orchestration

The Microsoft Agent Framework uses a graph-based workflow approach instead of AutoGen's event-driven model:

```python
workflow = AgentWorkflow(
    agents=[agent1, agent2, agent3],
    entry_point="agent1"
)

result = await workflow.run(prompt, max_iterations=100)
```

### Agent Thread Management

Conversation state is explicitly managed through `AgentThread`:

```python
thread = AgentThread()
thread.messages.append({
    'role': 'user',
    'content': prompt
})
```

### Checkpointing

Long-running analyses benefit from automatic checkpointing:

```python
checkpoint_manager = CheckpointManager()
await checkpoint_manager.save(thread, agent_metrics)
```

## Performance Improvements

The Microsoft Agent Framework implementation offers several performance benefits:

1. **Better Resource Management**: Explicit thread management reduces memory overhead
2. **Improved Streaming**: Native streaming support with `run_stream()`
3. **Checkpoint Recovery**: Can resume from checkpoints after interruptions
4. **Type Safety**: Stricter typing catches errors at development time

## Configuration

The implementation uses the same environment variables as AutoGen:

- `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`: API key for model access
- `LAUNCHDARKLY_SDK_KEY`: LaunchDarkly SDK key
- `LAUNCHDARKLY_API_KEY`: LaunchDarkly API key

## Testing

To test the migration:

1. Run both AutoGen and Microsoft Agent Framework versions with the same input
2. Compare the outputs in `results/autogen/` and `results/microsoft_agent/`
3. Verify metrics are correctly tracked in LaunchDarkly
4. Check token counts and cost calculations match

## Known Differences

While we've maintained feature parity, there are some implementation differences:

1. **Message Format**: Microsoft Agent Framework uses a different internal message format
2. **Handoff Mechanism**: Transfer tools are generated dynamically rather than using `Handoff` objects
3. **Termination**: Uses content-based termination detection instead of condition objects
4. **Tool Registration**: Tools use the `@tool` decorator pattern

## Future Enhancements

Potential improvements leveraging Microsoft Agent Framework features:

1. **Human-in-the-Loop**: Add approval workflows for critical decisions
2. **Advanced Checkpointing**: Implement resume-from-failure capabilities
3. **Middleware Integration**: Add custom middleware for logging and monitoring
4. **Workflow Visualization**: Generate visual representations of agent interactions

## Troubleshooting

### Common Issues

1. **Package Not Found**: Ensure `agent-framework` is installed via pip
2. **API Key Errors**: Verify environment variables are set correctly
3. **Tool Loading Failures**: Check that shared tools are compatible with the `@tool` decorator

### Debug Mode

Enable detailed logging by setting:
```bash
export DEBUG=true
```

## Resources

- [Microsoft Agent Framework Documentation](https://learn.microsoft.com/en-us/agent-framework/)
- [Migration Guide from AutoGen](https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/)
- [Agent Framework GitHub Repository](https://github.com/microsoft/agent-framework)