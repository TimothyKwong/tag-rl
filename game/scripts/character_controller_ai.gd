extends AIController3D
class_name RLAIController3D


@onready var manager: GameManager = $/root/Game/GameManager
@export var controller: CharacterController
@export var perception: CharacterPerception

@onready var self_agent: Character = get_parent()

var last_action: int = -1


func _ready() -> void:
	super()
	# Delays execution until the current node and all scene tree references are 
	# fully initialized and ready.
	if manager:
		_handle_training_mode.call_deferred()
	else:
		push_warning("[AIController3D] GameManager reference missing!")


func _handle_training_mode() -> void:
	if control_mode == ControlModes.TRAINING:
		if OS.is_debug_build():
			print("[AIController3D] RL training mode detected. " +
			"Disabling auto_reset and setting game mode to ai vs ai.")
		manager.auto_reset = false
		manager.character_manager.set_ai_vs_ai()


#-- Methods that need implementing using the "extend script" option in Godot --#
func get_obs() -> Dictionary:
	# Position (x y)
	# Velocity (xd yd)
	# Acceleration (xdd ydd)
	# Heading (s c) <- y x
	# Role (0,1,2)
	# Type (0,1,2)
	
	# -- State: Agents' state --
	var agents_state: Array = [] # [[egoagent_features], [agent_features]]
	for character: Character in perception.visible_agents:  # POMDP
		var vel := character.velocity / character.MAX_SPEED # Normalization
		var acc := character.get_decision_acceleration()    # Normalization
		agents_state.append([
			character.global_position.x, 
			character.global_position.y, 
			character.global_position.z,
			vel.x, 
			vel.y, 
			vel.z,
			acc.x, 
			acc.y, 
			acc.z, 
			character.heading.y, # sine
			character.heading.x, # cosine
			float(character.role), # Role (0,1)
			float(character.controller._is_player_type) # Type (0,1)
		])
	
	# -- State: Obstacles' state --
	var obstacles_state: Array = []
	for obstacle in manager.world.obstacles._active_obstacles:
		var data := manager.world.obstacles._active_obstacles[obstacle]
		obstacles_state.append([
			obstacle.global_position.x,
			obstacle.global_position.y,
			obstacle.global_position.z,
			0.0, 0.0, 0.0, # velocity
			0.0, 0.0, 0.0, # acceleration
			sin(obstacle.global_rotation.y),
			cos(obstacle.global_rotation.y),
			float(data.role), # Role (2)
			float(data.type) # Type (2)
		])
	
	# -- Map: Screen image --
	var image_array: PackedFloat32Array = perception.get_camera_image()
	
	# -- Lidar: 3D raycast --
	var lidar_array: PackedFloat32Array = perception.get_lidar_state()
	
	return {
		"agents_state": agents_state,
		"obstacles_state": obstacles_state,
		"map": image_array, # (RGB, 128x128x3, 0.0-1.0)
		"lidar": lidar_array, # (N rays * N pitches, 0.0-1.0)
	}


func get_reward() -> float:
	const TERMINATION_REWARD: float = 1.0
	const PROXIMITY_MULTIPLIER: float = 0.009
	const APPROACH_MULTIPLIER: float = 0.01
	const TIMESTEP_REWARD: float = 0.001      # 1.0 over 1000 steps
	const FALL_PENALTY: float = -0.25
	
	const MATCH_RESETTING := manager.MatchState.RESETTING
	const MATCH_OVER := manager.MatchState.MATCH_OVER
	const CHASING := GlobalConfig.EntityRole.CHASING
	
	# Reset fall state, so state doesn't leak into the next step or episode. 
	# Reset prior to the following return.
	var fell := self_agent.fell
	self_agent.fell = false 
	
	# Do not assign reward during reset phase
	if manager.current_match_state == MATCH_RESETTING:
		return 0.0
	
	# --- TERMINATION REWARD ---
	# Chaser is rewarded when chaser catches runner.
	var is_chaser := (self_agent.role == CHASING)
	if manager.current_match_state == MATCH_OVER:
		return TERMINATION_REWARD if is_chaser else -TERMINATION_REWARD
	
	# Runner is rewarded when surviving until timeout/truncation (not implemented).
	
	# --- DENSE REWARDS ---
	var min_distance := 9999.0
	var approach_reward := -1.0
	
	var self_pos := self_agent.global_position
	var self_vel := self_agent.velocity
	
	# Calculate distance and approaching velocity relative to opponents.
	# Privileged information
	for agent in manager.world.active_agents:
		# Skip self and teammates
		if agent == self_agent or agent.role == self_agent.role:
			continue
		# Chaser Perspective: If you are 1 Chaser hunting 2 Runners, you can 
		# only chase one at a time. If you averaged the distances, your reward 
		# gets penalized by the Runner on the other side of the map, 
		# Focusing on the closest agent prevents conflicting signals.
		# Runner Perspective: If you are 1 Runner escaping 2 Chasers, the immediate 
		# threat is always the closest Chaser. If tagged by the closer one, you lose.
		var agent_pos := agent.global_position
		var dist_to_opp := self_pos.distance_to(agent_pos)
		min_distance = min(min_distance, dist_to_opp)
		
		# Approach Velocity
		var agent_vel := agent.velocity
		var rel_pos := agent_pos - self_pos
		var closing_vel := self_vel - agent_vel
		# Dot product determines how fast the gap is shrinking along the LOS
		var approach_speed := closing_vel.dot(rel_pos.normalized())
		var max_closing_speed := self_agent.MAX_SPEED + agent.MAX_SPEED
		var minmax_norm := approach_speed / max_closing_speed
		var new_approach_reward = clamp(minmax_norm, -1.0, 1.0)
		approach_reward = max(approach_reward, new_approach_reward)
	
	# Calculate base rewards
	var max_distance := manager.world.grid_map.get_diagonal_length() # 14.14
	var proximity_reward = 1.0 - clamp(min_distance, 0.0, max_distance) / max_distance
	var role_sign := 1.0 if is_chaser else -1.0
	var base_reward = (proximity_reward * PROXIMITY_MULTIPLIER \
					 + approach_reward * APPROACH_MULTIPLIER) \
					 * role_sign
	
	# Calculate timestep penalty
	# Prior to this new penalty, the runner received a TIMESTEP_REWARD for simply surviving, 
	# but this, inadvertently, promotes any behaviour while the chaser learns to chase.
	# Thus, the motivation is to disincentive the runner from being rewarded for any behaviour, 
	# while pushing the chaser's policy to learn to catch the runner faster.
	if is_chaser:
		base_reward -= TIMESTEP_REWARD
	
	# Calculate fall penalty
	# The motivation for applying the fall penalty is to discourage the agents from falling off
	# the map whether randomly or strategically.
	var fall_penalty = FALL_PENALTY if fell else 0.0
	base_reward += fall_penalty
	
	return base_reward


func get_action_space():
	# 4 buttons, each button has 2 choices (0 or 1)
	return { 
		"actions": {
			"size": 16, 
			"action_type": "discrete"
		}
	}


func set_action(action) -> void:
	# By updating decision velocity in set_action, the update can sync with action_repeat
	self_agent.update_decision_velocity()
	
	if not controller or not controller.is_controlled_by_ai():
		return
	
	var action_value = int(action["actions"])
	last_action = action_value
	
	var left  = (action_value >> 3) & 1
	var right = (action_value >> 2) & 1
	var up    = (action_value >> 1) & 1
	var down  = (action_value >> 0) & 1
	
	var input_x = float(right) - float(left)
	var input_y = float(down) - float(up)
	
	controller.ai_input_dir = Vector2(input_x, input_y).normalized()

#-----------------------------------------------------------------------------#


#-- Methods that may require implementing when using the "extend script" option --#
# Only needed if you are recording expert demos with this AIController
func get_action() -> Array:
	return []

# -----------------------------------------------------------------------------#


func _physics_process(delta: float) -> void:
	super(delta)
	check_done()


func get_obs_space() -> Dictionary:
	var obs = get_obs()
	
	var n_agents = len(obs["agents_state"])
	var agents_shape = 13
	var n_obstacles = len(obs["obstacles_state"])
	var obstacles_shape = 13
	var map_shape = len(obs["map"])
	var lidar_shape = len(obs["lidar"])
	
	return {
		"agents_state": {"size": [n_agents, agents_shape], "space": "box"},
		"obstacles_state": {"size": [n_obstacles, obstacles_shape], "space": "box"},
		"map": {"size": [map_shape], "space": "box"},
		"lidar": {"size": [lidar_shape], "space": "box"},
	}


func reset() -> void:
	super()
	manager.reset_round(true, true, true, true)
	#manager.reset_score() # [Optional]


func check_done() -> void:
	done = (manager.current_match_state == manager.MatchState.MATCH_OVER)


func get_info() -> Dictionary:
	return {
		"action_sent": last_action,
	}
