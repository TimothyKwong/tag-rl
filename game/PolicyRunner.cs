using Godot;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Runs a policy exported by export_policy_onnx.py (baseline or wm). Replaces ONNXInference.cs.
///
/// Model inputs : agents_state, obstacles_state, map, lidar   (+ memory for the wm model)
/// Model outputs: logits, action                              (+ next_memory for the wm model)
/// The inputs are the raw values from get_obs(), passed as they are (agents_state and obstacles_state as arrays of
/// rows, map and lidar as PackedFloat32Array). The model does the preprocessing (padding, mask, role, egocentric,
/// symlog), so nothing is computed here or in the game; this class only flattens the rows into tensors.
/// The memory is kept here, one slot per agentId, so the game only has to call ResetAgent at episode start.
///
/// GDScript:
///     var runner = load("res://PolicyRunner.cs").new()
///     var n_actions = runner.Initialize(ProjectSettings.globalize_path("res://policy.onnx"))
///     var obs = agent.get_obs()
///     var action = runner.RunInference(agent_id, obs["agents_state"], obs["obstacles_state"], obs["map"], obs["lidar"], true)
///     runner.ResetAgent(agent_id)        # at the start of every episode
/// </summary>

public partial class PolicyRunner : RefCounted
{
	private InferenceSession _session;
	private bool _stateful;
	private int[] _agentsDims, _obstaclesDims, _mapDims, _lidarDims;
	private int _memoryDim;
	private readonly Dictionary<int, float[]> _memory = new();

	/// <summary>Loads the model. Returns the number of actions, or -1 on error.</summary>
	public int Initialize(string modelPath)
	{
		try
		{
			_session = new InferenceSession(modelPath);
		}
		catch (System.Exception e)
		{
			GD.PushError($"PolicyRunner: cannot load '{modelPath}': {e.Message}");
			return -1;
		}

		var inputs = _session.InputMetadata;
		foreach (var name in new[] { "agents_state", "obstacles_state", "map", "lidar" })
		{
			if (!inputs.ContainsKey(name))
			{
				GD.PushError($"PolicyRunner: model has no input '{name}'. Inputs: {string.Join(", ", inputs.Keys)}. Re-export with the new export_policy_onnx.py.");
				return -1;
			}
		}
		_agentsDims = inputs["agents_state"].Dimensions;
		_obstaclesDims = inputs["obstacles_state"].Dimensions;
		_mapDims = inputs["map"].Dimensions;
		_lidarDims = inputs["lidar"].Dimensions;

		_stateful = inputs.ContainsKey("memory");
		if (_stateful)
		{
			_memoryDim = inputs["memory"].Dimensions[0];
		}

		_memory.Clear();
		return _session.OutputMetadata["logits"].Dimensions[0];
	}

	/// <summary>Forgets the memory of one agent. Call at the start of every episode.</summary>
	public void ResetAgent(int agentId) => _memory.Remove(agentId);

	public void ResetAll() => _memory.Clear();

	/// <summary>Returns the action index, or -1 on error. greedy = false samples from the softmax of the logits.</summary>
	public int RunInference(int agentId, Godot.Collections.Array agentsRows, Godot.Collections.Array obstaclesRows,
							float[] map, float[] lidar, bool greedy)
	{
		float[] agentsState = FlattenRows(agentsRows);
		float[] obstaclesState = FlattenRows(obstaclesRows);
		if (_session == null)
		{
			GD.PushError("PolicyRunner: call Initialize first.");
			return -1;
		}
		var agentsDims = Shape("agents_state", _agentsDims, agentsState);
		var obstaclesDims = Shape("obstacles_state", _obstaclesDims, obstaclesState);
		var mapDims = Shape("map", _mapDims, map);
		var lidarDims = Shape("lidar", _lidarDims, lidar);
		if (agentsDims == null || obstaclesDims == null || mapDims == null || lidarDims == null)
		{
			return -1;
		}

		var inputs = new List<NamedOnnxValue>
		{
			NamedOnnxValue.CreateFromTensor("agents_state", new DenseTensor<float>(agentsState, agentsDims)),
			NamedOnnxValue.CreateFromTensor("obstacles_state", new DenseTensor<float>(obstaclesState, obstaclesDims)),
			NamedOnnxValue.CreateFromTensor("map", new DenseTensor<float>(map, mapDims)),
			NamedOnnxValue.CreateFromTensor("lidar", new DenseTensor<float>(lidar, lidarDims)),
		};
		if (_stateful)
		{
			if (!_memory.TryGetValue(agentId, out var memory))
			{
				memory = new float[_memoryDim];    // first step of an episode: action 0 (idle), zero LSTM state
				_memory[agentId] = memory;
			}
			inputs.Add(NamedOnnxValue.CreateFromTensor("memory", new DenseTensor<float>(memory, new[] { _memoryDim })));
		}

		using var results = _session.Run(inputs);
		float[] logits = results.First(r => r.Name == "logits").AsEnumerable<float>().ToArray();
		int action = greedy
			? (int)results.First(r => r.Name == "action").AsEnumerable<long>().First()
			: Sample(logits);

		if (_stateful)
		{
			float[] next = results.First(r => r.Name == "next_memory").AsEnumerable<float>().ToArray();
			next[0] = action;    // the action actually played (differs from the greedy one when sampling)
			_memory[agentId] = next;
		}
		return action;
	}

	/// <summary>Releases the model.</summary>
	public void Close()
	{
		_session?.Dispose();
		_session = null;
		_memory.Clear();
	}

	/// <summary>[[13 floats], [13 floats], ...] -> one flat float[], row-major.</summary>
	private static float[] FlattenRows(Godot.Collections.Array rows)
	{
		var flat = new List<float>();
		foreach (Variant row in rows)
		{
			foreach (Variant value in row.AsGodotArray())
			{
				flat.Add(value.AsSingle());
			}
		}
		return flat.ToArray();
	}

	/// <summary>Tensor shape for a flat array: the model's dims, with the dynamic one (if any) taken from the length.</summary>
	private static int[] Shape(string name, int[] modelDims, float[] data)
	{
		if (data == null)
		{
			GD.PushError($"PolicyRunner: '{name}' is null.");
			return null;
		}
		var dims = (int[])modelDims.Clone();
		int fixedProduct = dims.Where(d => d > 0).Aggregate(1, (a, b) => a * b);
		int dynamicAxis = System.Array.FindIndex(dims, d => d <= 0);
		if (dynamicAxis >= 0)
		{
			dims[dynamicAxis] = data.Length / fixedProduct;
		}
		if (dims.Aggregate(1, (a, b) => a * b) != data.Length)
		{
			return null;
		}
		return dims;
	}

	private static int Sample(float[] logits)
	{
		float max = logits.Max();
		float[] p = logits.Select(l => System.MathF.Exp(l - max)).ToArray();
		float r = GD.Randf() * p.Sum();
		float acc = 0f;
		for (int i = 0; i < p.Length; i++)
		{
			acc += p[i];
			if (r <= acc)
			{
				return i;
			}
		}
		return p.Length - 1;
	}
}
