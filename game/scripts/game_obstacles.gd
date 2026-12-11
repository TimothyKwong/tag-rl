extends Node3D
class_name GameObstacles


enum ObstacleRole { STATIC }
enum ObstacleType { 
	ARCH, 
	CYLINDER, 
	FUNNEL, 
	PRISM, 
	PYRAMID, 
	RAMP,
	}

## Maps each obstacle type to its respective scene file path for instantiation.
const OBSTACLE_PATHS: Dictionary = {
	ObstacleType.ARCH: "res://scenes/arch.tscn",
	ObstacleType.CYLINDER: "res://scenes/cylinder.tscn",
	ObstacleType.FUNNEL: "res://scenes/funnel.tscn",
	ObstacleType.PRISM: "res://scenes/prism.tscn",
	ObstacleType.PYRAMID: "res://scenes/pyramid.tscn",
	ObstacleType.RAMP: "res://scenes/ramp.tscn",
}

## The time (in seconds) it takes for the obstacles to complete their animation.
@export var transition_speed: float = 0.375
## The vertical offset for the animation (how high in the sky they start).
@export var drop_distance: float = 10.0
## The maximum random delay (in seconds) before an obstacle starts falling.
@export var max_fall_delay: float = 0.60
## The maximum random delay (in seconds) before an obstacle starts rising back up.
@export var max_rise_delay: float = 0.15
## Set to the obstacle's collision layer
@export_flags_3d_physics var obstacle_collision_layer: int = 1 << 2

## Cache pre-loaded obstacles for future use { ObstacleType: Array[Node3D] }
var _obstacle_cache: Dictionary = {}
## Stores bounding box sizes to handle physics alignment { ObstacleType: Vector3 }
var _obstacle_dimensions: Dictionary[ObstacleType, Vector3] = {}
## Tracks obstacles currently in the game world { Node3D: ... }
var _active_obstacles: Dictionary[Node3D, ObstacleData] = {}
## Active animations
var _active_tween: Tween = null

## Struct-like helper to pass obstacle data safely
## Usage: ObstacleData.new(preload("res://scenes/rock.tscn"), Vector3(0,0,0))
class ObstacleData:
	var scene: PackedScene
	var type: ObstacleType
	var role: ObstacleRole
	var target_position: Vector3
	var target_rotation_degrees: Vector3
	
	func _init(
		p_scene: PackedScene, 
		p_type: ObstacleType, 
		p_role: ObstacleRole = ObstacleRole.STATIC,
		p_pos := Vector3.ZERO,
		p_rot := Vector3.ZERO
	):
		self.scene = p_scene
		self.type = p_type
		self.role = p_role
		self.target_position = p_pos
		self.target_rotation_degrees = p_rot


func _ready() -> void:
	_preload_obstacle_scene()
	_cache_obstacle_dimensions()


# --- OBSTACLE DATA CACHING ---

## Run once at startup to cache the loaded obstacle scene
func _preload_obstacle_scene() -> void:
	for type in OBSTACLE_PATHS:
		var path = OBSTACLE_PATHS[type]
		if ResourceLoader.exists(path):
			_obstacle_cache[type] = load(path)
		else:
			push_warning("[GameObstacle] Obstacle scene path not found: ", path)


## Runs once at startup to cache the true size of each obstacle shape
func _cache_obstacle_dimensions() -> void:
	_obstacle_dimensions.clear()
	
	for type in ObstacleType.values():
		# Instantiate the scene purely in memory—no add_child() needed!
		var scene = _obstacle_cache[type]
		var instance = scene.instantiate()
		
		# Find all visual components (incl. MeshInstances3D)
		var mesh_nodes = instance.find_children("*", "MeshInstance3D", true, false)
		if instance is MeshInstance3D:
			mesh_nodes.append(instance)
		
		if mesh_nodes.is_empty():
			_obstacle_dimensions[type] = Vector3.ZERO
			instance.free() # Use free() since it was never in the tree
			continue
		
		# Combine AABBs relative to the instance's root using local transforms
		var first_node = mesh_nodes[0]
		
		var to_local_space: Transform3D = Transform3D.IDENTITY
		if first_node != instance:
			to_local_space = first_node.transform
		var total_aabb: AABB = to_local_space * first_node.get_aabb()
		
		# Merge all other visual nodes accurately
		for i in range(1, mesh_nodes.size()):
			var node = mesh_nodes[i]
			
			# Trace local transforms up to the instance root
			var node_to_local: Transform3D = Transform3D.IDENTITY
			var current_node = node
			while current_node != instance and current_node != null:
				node_to_local = current_node.transform * node_to_local
				current_node = current_node.get_parent()
				
			var transformed_aabb = node_to_local * node.get_aabb()
			total_aabb = total_aabb.merge(transformed_aabb)
		
		# Cache the final dimensions (Width, Height, Depth)
		_obstacle_dimensions[type] = total_aabb.size
		
		instance.free()


# --- OBSTACLE LIFECYCLE AND STATE ---

## Retrieves a pre-loaded obstacle scene from the internal cache.
##
## [b]Parameters:[/b]
## - [param type]: The [enum ObstacleType] key used for the lookup.
##
## [b]Returns:[/b] The matching [PackedScene] resource if cached.
##
## [b]Note:[/b] Function used by game_world.gd
func get_obstacle_scene(type: ObstacleType) -> PackedScene:
	return _obstacle_cache.get(type)


## Instantiates and registers a list of obstacles into the world.
##
## [b]Parameters:[/b]
## - [param obstacle_list]: An array of [ObstacleData] defining the scenes and transforms.
func add_active_obstacles(layout_data: Array[ObstacleData]) -> void:
	for data in layout_data:
		if not data.scene: 
			continue
		
		var obstacle = data.scene.instantiate() as Node3D
		add_child(obstacle)
		
		# TODO: Nice if could store data inside obstacle and
		# access using obstacle.data.target_position rather than
		# using a manual dictionary
		
		_active_obstacles[obstacle] = data


## Instantly deletes all active obstacles from the scene and memory.
func clear_active_obstacles() -> void:
	for obstacle in _active_obstacles.keys():
		if is_instance_valid(obstacle):
			obstacle.free() # Instant deletion
	_active_obstacles.clear()


## Instantly spawns obstacles directly at their ground targets with active collisions.
##
## Instantiates the obstacle list and immediately spawns each node at its 
## final position. No drop animations. Different from `animate_obstacle_drop`.
##
## [b]Parameters:[/b]
## - [param obstacle_list]: An array of [ObstacleData] configuration resources to spawn.
func instant_obstacle_drop(obstacle_list: Array[ObstacleData]) -> void:
	add_active_obstacles(obstacle_list)
	# Immediately snap to the ground and turn on physics
	for obstacle: Node3D in _active_obstacles.keys():
		obstacle.global_position = _active_obstacles[obstacle].target_position
		obstacle.rotation_degrees = _active_obstacles[obstacle].target_rotation_degrees
		_set_obstacle_physics_active(obstacle, true)


## Helper function to toggle collisions
func _set_obstacle_physics_active(obstacle: Node3D, active: bool) -> void:
	var shape = obstacle.get_node_or_null("CollisionShape3D") as CollisionShape3D
	if shape: shape.disabled = !active


# --- ANIMATIONS ---

## Handles obstacle animations by disabling collisions and tweening their height.
##
## Automatically decides whether obstacles drop down from the sky or rise up 
## out of sight. It adds random start delays to each obstacle to create a 
## natural, staggered animation effect.
##
## [b]Parameters:[/b]
## - [param is_dropping]:
##   If [code]true[/code], obstacles drop down. If [code]false[/code], they rise out of view.
## - [param max_delay]: The maximum random wait time (in seconds) before movement starts.
## - [param ease_type]: The [enum Tween.EaseType] used to smooth the motion transition.
func _animate_obstacle_transition(is_dropping: bool, max_delay: float, ease_type: int) -> void:
	# Kill the previous tween if it is still running
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()
	
	if _active_obstacles.is_empty():
		return
	
	_active_tween = create_tween().set_parallel(true)
	
	for obstacle in _active_obstacles.keys():
		if not is_instance_valid(obstacle): continue
		
		_set_obstacle_physics_active(obstacle, false)
		
		var ground_pos = _active_obstacles[obstacle].target_position
		var sky_pos = ground_pos + Vector3(0, drop_distance, 0)
		
		var start_pos = sky_pos if is_dropping else ground_pos
		var target_pos = ground_pos if is_dropping else sky_pos
		var random_delay = randf_range(0.0, max_delay)
		
		var ground_rot = _active_obstacles[obstacle].target_rotation_degrees
		var default_rot = Vector3.ZERO
		
		#var start_rot = default_rot if is_dropping else ground_rot
		var target_rot = ground_rot if is_dropping else default_rot
		
		# --- DROP-IN HANDLING ---
		if is_dropping:
			# Immediately hide obstacles, so not seen waiting to drop at skyline.
			obstacle.visible = false
			obstacle.global_position = start_pos
			#obstacle.global_rotation_degrees = start_rot # <- Needed if rot not zeroed in tscn
			
			# When the delay finishes, make obstacle visible
			_active_tween.tween_callback(func(): obstacle.visible = true)\
				.set_delay(random_delay)
			
			# Animate Position
			_active_tween.tween_property(obstacle, "global_position", target_pos, transition_speed)\
				.set_trans(Tween.TRANS_CUBIC)\
				.set_ease(ease_type)\
				.set_delay(random_delay)
			
			# Animate Rotation
			_active_tween.tween_property(obstacle, "global_rotation_degrees", target_rot, transition_speed)\
				.set_trans(Tween.TRANS_CUBIC)\
				.set_ease(ease_type)\
				.set_delay(random_delay)
		
		# --- EXIT HANDLING ---
		if not is_dropping:
			# Use an explicit lambda with a bound variable for safety
			var make_hidden = func(node: Node3D):
				if is_instance_valid(node):
					node.visible = false
			
			_active_tween.tween_callback(
				make_hidden.bind(obstacle)
			).set_delay(random_delay)
		
	await _active_tween.finished


## Spawns obstacles in the sky and animates them dropping to the ground.
##
## Creates the obstacle nodes high up, runs a staggered falling animation, 
## and automatically turns on their physics collisions once they land.
##
## [b]Parameters:[/b]
## [param obstacle_list]: An array of [ObstacleData] configurations to create.
func animate_obstacle_drop(obstacle_list: Array[ObstacleData]) -> void:
	# Spawn obstacles in sky
	add_active_obstacles(obstacle_list)
	
	# Animate obstacles onto ground
	await _animate_obstacle_transition(true, max_fall_delay, Tween.EASE_OUT)
	
	# Turn on collisions
	for obstacle in _active_obstacles.keys():
		_set_obstacle_physics_active(obstacle, true)


## Animates active obstacles moving up into the sky before deleting them.
##
## Moves all tracked obstacles upward out of view using a smooth transition, 
## then cleans them up completely from memory. Exits safely if no obstacles exist.
func animate_obstacle_rise() -> void:
	if _active_obstacles.is_empty(): 
		return
	
	await _animate_obstacle_transition(false, max_rise_delay, Tween.EASE_IN)
	
	clear_active_obstacles()


# --- OBSTACLE GENERATION AND VERIFICATION ---

## Calculates a random valid rotation based on specific obstacle rules.
##
## Restricts certain obstacle types (like ramps or arches) to clean 90-degree 
## turns so they snap correctly to the environment grid layout.
##
## [b]Parameters:[/b]
## [param type]: The specific [enum GameObstacles.ObstacleType] to evaluate.
func get_random_valid_rotation(type: GameObstacles.ObstacleType) -> Vector3:
	var final_rot = Vector3.ZERO
	
	var step_90 = [0.0, 90.0, 180.0, -90.0]
	var fixed = Vector3.ZERO
	
	# Apply constraints
	match type:
		GameObstacles.ObstacleType.ARCH:
			final_rot = Vector3(0.0, step_90.pick_random(), 0.0)
		
		GameObstacles.ObstacleType.PYRAMID:
			final_rot = Vector3(0.0, step_90.pick_random(), 0.0)
		
		GameObstacles.ObstacleType.RAMP:
			final_rot = Vector3(0.0, step_90.pick_random(), 0.0)
		
		# Shapes' rotation constraints here
		
		_:
			return fixed # Default is no rotation
	
	return final_rot


## Calculates a random spawn position within the map limits.
##
## Selects random horizontal coordinates inside the map boundaries while 
## respecting a wall safety padding. Can apply custom height offsets 
## depending on the obstacle type.
##
## [b]Parameters:[/b]
## [param type]: The specific [enum GameObstacles.ObstacleType] being placed.
## [param map_min]: The minimum [Vector3] corner coordinates of the map bounds.
## [param map_max]: The maximum [Vector3] corner coordinates of the map bounds.
## [param padding]: The horizontal safety distance to keep away from outer walls.
##
## [b]Returns:[/b] A [Vector3] coordinate representing the safe spawn position.
func get_random_valid_position(
	type: GameObstacles.ObstacleType,
	map_min: Vector3, 
	map_max: Vector3, 
	padding: float
) -> Vector3:
	# Calculate bound positions using global coordinates
	var test_x = randf_range(map_min.x + padding, map_max.x - padding)
	var test_z = randf_range(map_min.z + padding, map_max.z - padding)
	var base_pos = Vector3(test_x, map_max.y, test_z)
	
	# Apply constraints
	match type:
		# Shapes' position constraint here
		_:
			return base_pos
