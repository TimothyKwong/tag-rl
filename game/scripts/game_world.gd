## Manages the life cycle, positioning, and safety boundaries of 
## agents and procedural obstacles within a GridMap environment.
##
## [b]Core Responsibilities:[/b]
## * [b]Map Boundaries:[/b] Establishes world bounds via [GridMap] and Out-of-Bounds (OOB) respawn.
## * [b]Agent Management:[/b] Handles agent spawning, activation/deactivation, and teleportation.
## * [b]Procedural Generation:[/b] Generates non-overlapping obstacle layouts using [AABB].

extends Node3D
class_name GameWorld


# Spawn settings
## Vertical distance above the ground where the agent spawns at.
@export var agent_spawn_height := 0.05
## Minimum distance to spawn agents away from each other.
## This distance is in 3D Cartesian coordinate space.
@export var agent_min_spacing := 3.5
## Distance an agent can fall below ground level before triggering out-of-bounds.
## Account for the maximum time it takes an agent to cross the map when setting the 
## fall distance limit. An agent (runner) could abuse no-wall infinite fall if spawn
## point is set close to map's edge.
@export var agent_oob_threshold := 10.0
## Horizontal padding from map edges to keep spawns comfortably inside the playable area.
@export var agent_spawn_inset := Vector2(2.3, 2.3) # X and Z offset

# Spawn state
var active_agents: Array[Character] = []
var spawned_positions: Array[Vector3] = []
var obstacle_layout: Array[GameObstacles.ObstacleData] = []
var spawn_inset := Vector3(agent_spawn_inset.x, 0.0, agent_spawn_inset.y)

# Map settings
var map_min_bounds := Vector3.ZERO
var map_max_bounds := Vector3.ZERO
var oob_threshold := 0.0
@export var grid_map: GameGridMap
func animate_floor_rise(): await grid_map.animate_floor_rise()
func animate_floor_drop(): await grid_map.animate_floor_drop()

# Obstacle settings
const SPAWN_CLEARANCE := 0.5
var obstacle_aabbs: Array[AABB] = []
@export var obstacles: GameObstacles
@export var max_map_obstacles: int = 6
@onready var default_obstacle_layout: Array[GameObstacles.ObstacleData] = [
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.ARCH), 
		obstacles.ObstacleType.ARCH,
		obstacles.ObstacleRole.STATIC, 
		Vector3(-0.56, 1.011, 3.002), # position
		Vector3(0.0, 0.0, 0.0), # rotation
	),
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.CYLINDER), 
		obstacles.ObstacleType.CYLINDER,
		obstacles.ObstacleRole.STATIC, 
		Vector3(-3.0, 1.0, 1.0), 
		Vector3(0.0, 0.0, 0.0), # rotation
	),
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.FUNNEL), 
		obstacles.ObstacleType.FUNNEL,
		obstacles.ObstacleRole.STATIC, 
		Vector3(0.0, 1.0, -3.0), 
		Vector3(0.0, 0.0, 0.0), # rotation
	),
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.PRISM), 
		obstacles.ObstacleType.PRISM,
		obstacles.ObstacleRole.STATIC, 
		Vector3(0.0, 1.0, 0.0), 
		Vector3(0.0, 0.0, 0.0), # rotation
	),
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.PYRAMID), 
		obstacles.ObstacleType.PYRAMID,
		obstacles.ObstacleRole.STATIC, 
		Vector3(3.0, 1.0, -3.0), 
		Vector3(0.0, 0.0, 0.0), # rotation
	),
	GameObstacles.ObstacleData.new(
		obstacles.get_obstacle_scene(obstacles.ObstacleType.RAMP), 
		obstacles.ObstacleType.RAMP,
		obstacles.ObstacleRole.STATIC, 
		Vector3(3.0, 1.0, 2.0), 
		Vector3(0.0, -90.0, 0.0), # rotation
	),
	]
func animate_in_new_obstacles(): await obstacles.animate_obstacle_drop(generate_obstacle_layout())
func animate_out_old_obstacles(): await obstacles.animate_obstacle_rise()

# Light settings
@export var lighting: GameLighting
func animate_new_lighting(rot_deg: float = NAN, duration: float = -1.0) -> void:
	if not lighting:
		return
	var target_deg := randf_range(0.0, 360.0) if is_nan(rot_deg) else rot_deg
	var final_duration := lighting.transition_speed if duration < 0.0 else duration
	lighting.set_y_rotation(target_deg, final_duration)


func _ready() -> void:
	_init_map_bounds()


func _physics_process(_delta: float) -> void:
	_check_oob()


## Calculate and cache map boundaries
func _init_map_bounds() -> void:
	# Assumptions: 
	# 1) Map size will not change (o/w run again)
	# 2) Map is flat.
	if not grid_map or grid_map.get_used_cells().is_empty():
		return
	
	map_min_bounds = grid_map.get_min_global()
	map_max_bounds = grid_map.get_max_global()
	
	oob_threshold = map_min_bounds.y - agent_oob_threshold


# TODO: Stuck spawning above no floor?
## Checks for Out of Bound agents
func _check_oob() -> void:
	for agent: Character in active_agents:
		var is_below_threshold := agent.global_position.y < oob_threshold
		if is_below_threshold:
			agent.fell = true
			respawn_agent(agent, false)


## Spawns, configures, and registers a set number of agents in the world.
## [br][br]
##
## [b]Usage:[/b] Call during initialization (like in [code]_ready()[/code]) 
## to set up player and AI instances, passing a collision function to handle tag events.
## [br][br]
##
## [b]Parameters:[/b]
## [param scene]: The [PackedScene] template to instantiate.
## [param n_agents]: The total number of agents to spawn.
## [param agent_role]: The initial gameplay role assigned to them.
## [param agent_color]: The [Color] theme applied to their visuals.
## [param is_player]: If [code]true[/code], enables player input control.
## [param on_tagged_callback]: The [Callable] triggered when an agent gets tagged.
func spawn_agents(
	scene: PackedScene, 
	n_agents: int, 
	agent_role: int,
	agent_color: Color,
	is_player: bool,
	on_tagged_callback: Callable
) -> void:
	for i in n_agents:
		# Instantiate and configure agent's properties and events
		var character = scene.instantiate() as Character
		add_child(character)
		character.setup(agent_role, agent_color, is_player)
		character.tagged.connect(on_tagged_callback)
		
		# Position & Spawn
		_set_spawn_position(
			character, 
			_get_random_spawn_position(map_min_bounds, map_max_bounds, character, spawn_inset)
		)
		respawn_agent(character, false)
		
		active_agents.append(character)


## Removes a specific agent from the game world.
## Note: Use sparingly, sorts in ai_character_controller.gd and sync.gd cannot handle
##
## [b]Parameters:[/b]
## [param agent]: Agent to be destroyed.
func remove_agent(agent: Character) -> void:
	if not is_instance_valid(agent): 
		return
	
	active_agents.erase(agent)
	
	agent.queue_free()


## Find a random, valid spawn position within the map boundaries. 
## [br][br]
## 
## [b]Parameters:[/b]
## [param map_min] / [param map_max]: Boundary limits of the map.
## [param character]: The agent requesting the spawn.
## [param offset]: Inset padding applied to the boundaries.
## [br][br]
## 
## [b]Returns:[/b] A global spawn position if one is found, else a default spawn position.
## [br][br]
## 
## [b]Note:[/b] This function only [i]calculates[/i] the position. You must manually 
## register the result to [member spawned_positions] using [method _set_spawn_position].
func _get_random_spawn_position(
	map_min: Vector3, 
	map_max: Vector3, 
	character: CharacterBody3D,
	offset := Vector3.ZERO
) -> Vector3:
	# Requirement for valid spawn:
	# 1. Ensure the position lands on a valid floor cell.
	# 2. Avoid overlapping with obstacles.
	# 3. Maintain a minimum distance from other (opp. role) spawned agents.
	var inner_min := map_min + offset
	var inner_max := map_max - offset
	
	var local_start := grid_map.to_local(map_min)
	var floor_cell_y := grid_map.local_to_map(local_start).y
	
	const MAX_ATTEMPTS := 500
	var min_spacing_sq := agent_min_spacing * agent_min_spacing
	
	for attempt in range(MAX_ATTEMPTS):
		var candidate_pos := Vector3(
			randf_range(inner_min.x, inner_max.x),
			map_max.y, 
			randf_range(inner_min.z, inner_max.z)
		)
		
		# Distance to Agents Check
		var too_close := false
		var p1 := Vector2(candidate_pos.x, candidate_pos.z)
		for pos in spawned_positions:
			var p2 := Vector2(pos.x, pos.z)
			if p1.distance_squared_to(p2) < min_spacing_sq:
				too_close = true
				break
		if too_close:
			continue
		
		# Position above Floor Check
		var local_pos = grid_map.to_local(candidate_pos)
		var target_cell = grid_map.local_to_map(local_pos)
		target_cell.y = floor_cell_y
		if not grid_map._cached_map_cells.has(target_cell):
			continue
		
		# Position inside Obstacle Check
		var blocked := false
		for box in obstacle_aabbs:
			var candidate_pos_at_box_height = Vector3(candidate_pos.x, box.get_center().y, candidate_pos.z)
			var is_candidate_near_xz = box.grow(0.5).has_point(candidate_pos_at_box_height)
			if is_candidate_near_xz:
				blocked = true
				break
		if blocked:
			continue
		
		# Apply a height offset (optional)
		candidate_pos.y += agent_spawn_height
		
		return candidate_pos
	
	# TODO: Current fallback causes both agents to spawn inside of each other when a safe spawn 
	# position is not found. Determine a method for 1v1 where safe spawn position is guarantee 
	# even in different map layouts.
	if OS.is_debug_build():
		push_warning("[GameWorld] No safe spawn position found after %d attempts." % MAX_ATTEMPTS)
	return Vector3(0.0, map_max.y, 0.0)


## Updates an agent's internal spawn information and prepares it for relocation.
##
## Call this function when [method _get_random_spawn_position] is called.
## It stages the position data for teleportation.
##
## [b]Parameters:[/b]
## [param agent]: The custom Character instance being repositioned.
## [param new_pos]: The raw target 3D world position coordinates.
func _set_spawn_position(agent: Character, new_pos: Vector3) -> void:
	agent.spawn_position = new_pos
	spawned_positions.append(new_pos)


## Physically teleports a specific agent to its designated spawn position 
## after allowing the engine to complete current-frame processes.
func _teleport_agent(agent: Character) -> void:
	#agent.velocity = Vector3.ZERO
	#agent.global_position = agent.spawn_position
	agent.teleport_to(agent.spawn_position)


## Resets and teleports a specific agent to their target destination.
##
## Use during gameplay for individual resets (e.g., dying, falling out of bounds, 
## or hitting hazards) without disrupting other agents.
##
## [b]Parameters:[/b]
## [param agent]: The custom Character instance being repositioned.
## [param to_random_position]: If [code]true[/code], picks a new safe location. 
##                             If [code]false[/code], uses their original [code]spawn_position[/code].
func respawn_agent(agent: Character, to_random_position: bool) -> void:
	# Note: Erase -> Get -> Read
	spawned_positions.erase(agent.spawn_position)
	
	var target_pos := (
		_get_random_spawn_position(map_min_bounds, map_max_bounds, agent, spawn_inset)
		if to_random_position else agent.spawn_position
	)
	_set_spawn_position(agent, target_pos)
	_teleport_agent(agent)
	
	# Waits for teleportation to finish before proceeding.
	await get_tree().process_frame


## Resets and teleports all active agents simultaneously.
##
## [b]Parameters:[/b]
## [param to_random_position]:
##   If [code]true[/code], spawns agents at safe, obstacle-free locations.
##   If [code]false[/code], returns everyone to their starting points.
func respawn_agents(to_random_position: bool) -> void:
	# Clear previous positions to track new set of spawn positions
	spawned_positions.clear()
	
	# Generating new spawn position per agent
	for agent in active_agents:
		var target_pos := (
			_get_random_spawn_position(map_min_bounds, map_max_bounds, agent, spawn_inset)
			if to_random_position else agent.spawn_position
		)
		_set_spawn_position(agent, target_pos)
	
	# Teleport agents to new spawn position
	for agent in active_agents:
		_teleport_agent(agent)
	
	# Waits for teleportation to finish before proceeding
	await get_tree().process_frame


## Fully disables agents, turning them invisible and stopping their physics.
func deactivate_agents() -> void:
	freeze_agents()
	hide_agents()


## Fully restores agents, turning them visible and resuming their physics.
func activate_agents() -> void:
	unfreeze_agents()
	show_agents()


## Stops physics processing for all valid active agents.
func freeze_agents() -> void:
	for agent in active_agents:
		if is_instance_valid(agent):
			agent.set_physics_process(false)


## Resumes physics processing for all valid active agents.
func unfreeze_agents() -> void:
	for agent in active_agents:
		if is_instance_valid(agent):
			agent.set_physics_process(true)


## Hides the visual representation of all valid active agents.
func hide_agents() -> void:
	for agent in active_agents:
		if is_instance_valid(agent):
			agent.visible = false


## Shows the visual representation of all valid active agents.
func show_agents() -> void:
	for agent in active_agents:
		if is_instance_valid(agent):
			agent.visible = true


## Returns the rotated obstacle's AABB, inflated by half the gap.
func _get_inflated_aabb(pos: Vector3, rot_deg: Vector3, size: Vector3, gap: float) -> AABB:
	var t_basis := Basis.from_euler(rot_deg * (PI / 180.0)).transposed()
	var half := size * 0.5
	var extents := Vector3(
		t_basis.x.abs().dot(half),
		t_basis.y.abs().dot(half),
		t_basis.z.abs().dot(half)
	)
	return AABB(pos - extents, extents * 2.0).grow(gap / 2.0)


func _finalize_layout(layout: Array[GameObstacles.ObstacleData]) -> Array[GameObstacles.ObstacleData]:
	obstacle_layout = layout
	
	# Rebuild the obstacle aabbs
	obstacle_aabbs.clear()
	for d in obstacle_layout:
		var size: Vector3 = obstacles._obstacle_dimensions[d.type]
		obstacle_aabbs.append(
			_get_inflated_aabb(d.target_position, d.target_rotation_degrees, size, 0.0)
		)
	
	return obstacle_layout


## Generates a non-overlapping procedural layout of obstacles across the map.
## 
## Randomly selects positions for a randomized pool of obstacle types. 
## It validates locations against active agents using distance checks, and 
## against already spawned obstacles using an **inflated AABB bounding box**
## to enforce a strict proximity buffer zone between structures.
##
## [b]Returns:[/b] An Array of [code]GameObstacles.ObstacleData[/code] ready for instantiation.
func generate_obstacle_layout() -> Array[GameObstacles.ObstacleData]:
	var padding := 1.20
	var obstacle_gap := 0.60
	var agent_clearance := 0.50
	var max_attempts := 100
	
	var pool: Array = GameObstacles.ObstacleType.values()
	pool.sort_custom(func(a, b):
		var sa: Vector3 = obstacles._obstacle_dimensions[a]
		var sb: Vector3 = obstacles._obstacle_dimensions[b]
		return sa.x * sa.y * sa.z > sb.x * sb.y * sb.z
	)
	pool = pool.slice(0, min(max_map_obstacles, pool.size()))
	
	# Points to avoid. Empty if no agents exist.
	var avoid: Array[Vector3] = []
	for agent in active_agents:
		if is_instance_valid(agent):
			avoid.append(agent.spawn_position)
			avoid.append(agent.global_position)
	
	var layout: Array[GameObstacles.ObstacleData] = []
	var aabbs: Array[AABB] = []
	
	for type in pool:
		var scene = obstacles.get_obstacle_scene(type)
		var size: Vector3 = obstacles._obstacle_dimensions[type]
		
		for attempt in max_attempts:
			var pos := obstacles.get_random_valid_position(
				type, map_min_bounds, map_max_bounds, padding
			)
			var rot := obstacles.get_random_valid_rotation(type)
			var box := _get_inflated_aabb(pos, rot, size, obstacle_gap)
			var agent_box := box.grow(agent_clearance)
			
			var ok := true
			for p in avoid:
				if agent_box.has_point(Vector3(p.x, box.get_center().y, p.z)):
					ok = false
					break
			if ok:
				for other in aabbs:
					if box.intersects(other):
						ok = false
						break
			if not ok:
				continue
			
			layout.append(GameObstacles.ObstacleData.new(
				scene, type, obstacles.ObstacleRole.STATIC, pos, rot
			))
			aabbs.append(box)
			break
	
	obstacle_layout = layout
	obstacle_aabbs = aabbs
	return layout


## Used by game_manager.gd reset_round()
func spawn_obstacle_layout_instant(spawn_queue: Array[GameObstacles.ObstacleData]) -> void:
	obstacles.instant_obstacle_drop(spawn_queue)


## Used by game_manager.gd reset_round()
func clear_obstacle_layout() -> void:
	obstacles.clear_active_obstacles()


## Gets the total number of active player agents
func get_player_count() -> int:
	return get_tree().get_nodes_in_group("player").size()


## Gets the total number of active enemy agents
func get_enemy_count() -> int:
	return get_tree().get_nodes_in_group("enemy").size()


## Prevents agents from overlapping with / being inside obstacles.
func settle_agents() -> void:
	await get_tree().physics_frame   # make sure new colliders are registered
	
	var space := get_world_3d().direct_space_state
	var rids: Array[RID] = []
	for a in active_agents:
		if is_instance_valid(a):
			rids.append(a.get_rid())
	
	for agent in active_agents:
		if not is_instance_valid(agent):
			continue
		var p := agent.global_position
		var q := PhysicsRayQueryParameters3D.create(
			p + Vector3(0, 10, 0), p - Vector3(0, 10, 0), 1 << 2  # obstacle layer only
		)
		q.exclude = rids
		var hit := space.intersect_ray(q)
		if hit.is_empty():
			continue
		var y: float = hit.position.y + agent.size.y / 2.0 + 0.05
		if y > p.y:  # only lift, never lower
			#agent.global_position.y = y
			#agent.velocity = Vector3.ZERO
			agent.teleport_to(Vector3(p.x, y, p.z))
			agent.spawn_position = agent.global_position
