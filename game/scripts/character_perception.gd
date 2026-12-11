extends Node3D
class_name CharacterPerception


@export var rl_camera: Camera3D
@export var subviewport: SubViewport
@export var texture_rect: TextureRect

@export_group("Line of Sight setting")
@export_range(1, 100, 1) var min_hits_to_see: int = 5
@export var vision_dist: float = 15.0 # Approx length of map
@export var player_mask: int = 2
@export var enemy_mask: int = 3
var visible_agents: Array[Character] = []

@export_group("3D Lidar settings")
@export var lidar_ray_count: int = 128
@export var lidar_pitch_rings: Array[float] = [
	-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0
]

# Collision layers
const LAYER_WORLD := 1 << 0      # inspector layer 1
const LAYER_WALL := 1 << 1       # layer 2
const LAYER_OBSTACLE := 1 << 2   # layer 3
const LAYER_CHARACTER := 1 << 3  # layer 4
# Line of sight: only things that can block sight between two characters
@export_flags_3d_physics var los_mask: int = LAYER_WALL | LAYER_OBSTACLE # 6
# Lidar: everything
@export_flags_3d_physics var lidar_mask: int = LAYER_WORLD | LAYER_WALL | LAYER_OBSTACLE  | LAYER_CHARACTER # 7


func _physics_process(_delta: float) -> void:
	update_visibility()


## Computes line-of-sight for all active agents and updates their respective 
## viewport mesh visibility layers.
## [b]Note:[/b] Camera3D and RLCamera3D are using cull mask to achieve this different
## perspective from main viewport (player) and sub viewport (enemy).
func update_visibility() -> void:
	var parent: Character = get_parent()
	if not is_instance_valid(parent): return
	
	var characters: Array[Character] = []
	characters.assign(get_tree().get_nodes_in_group("agents"))
	
	var space_state := get_world_3d().direct_space_state
	var my_layer := player_mask if parent.controller.is_player() else enemy_mask
	
	# --- DETECT PHASE ---
	var eye := global_position + parent.get_eye_level()
	var hits = _detect_via_precision_points(characters, parent, eye, space_state)
	
	visible_agents.clear()
	# Self is always visible
	visible_agents.append(parent)
	
	# --- APPLY PHASE ---
	for target in characters:
		if not is_instance_valid(target):
			continue
		
		# Ignore self, already added above
		if target == parent:
			continue
		
		# Teammates are always visible
		if target.role == parent.role:
			target.mesh_node.set_layer_mask_value(my_layer, true)
			visible_agents.append(target) # Track visible teammates
			continue
		
		# Enemies are visible with raycast hit
		var can_i_see_enemy: bool = hits.get(target, false)
		target.mesh_node.set_layer_mask_value(my_layer, can_i_see_enemy)
		if can_i_see_enemy:
			visible_agents.append(target)


## Extracts key vertices to represent the shape boundaries.
func _sample_target_points(target: Character) -> Array[Vector3]:
	var points: Array[Vector3] = [target.global_position] # Always start with the center
	
	var mesh_instance: MeshInstance3D = target.mesh_node
	var mesh: Mesh = mesh_instance.mesh
	if mesh.get_surface_count() == 0:
		return points
	
	var arrays := mesh.surface_get_arrays(0)
	var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	
	if vertices.is_empty():
		return points
	
	# Sample a few distributed vertices across whatever unique mesh shape they have.
	# Subtract 1 because the function adds the center point to the array at the beginning.
	var sample_count: int = max(1, min_hits_to_see - 1)
	
	# OPTIONAL ALTERNATIVE: If you want a 50% "buffer" of extra points 
	# so enemies don't have to be 100% visible when min_hits_to_see is low:
	# var sample_count: int = max(1, int(min_hits_to_see * 1.5) - 1)
	
	var step_size = max(1, int(ceil(float(vertices.size()) / float(sample_count))))
	
	# Use the target's unique global transform to convert local vertices to world space
	var target_transform = mesh_instance.global_transform
	for i in range(sample_count):
		var vertex_index = (i * step_size) % vertices.size()
		var local_vertex := vertices[vertex_index]
		var global_vertex = target_transform * local_vertex
		points.append(global_vertex)
	
	return points


## Updates target visibility layers by checking if enough precision anchors 
## clear line-of-sight obstacles from the agent's eye position.
func _detect_via_precision_points(
	characters: Array[Character],
	parent: Character, 
	eye: Vector3, 
	space_state: PhysicsDirectSpaceState3D
) -> Dictionary:
	var hits = {}
	# Cache my own sample points once to save performance
	var my_points := _sample_target_points(parent)
	
	for target: Character in characters:
		if not is_instance_valid(target): 
			continue
		
		#if target == parent or target.role == parent.role:
		if target.role == parent.role:
			hits[target] = true
			continue
		
		# Distance Check
		var eye_2d := Vector2(eye.x, eye.z)
		var target_2d := Vector2(target.global_position.x, target.global_position.z)
		var flat_dist := eye_2d.distance_to(target_2d)
		if flat_dist > vision_dist:
			hits[target] = false
			continue
		
		# Get target's eye position and target points
		var target_eye = target.global_position + target.get_eye_level()
		var target_points := _sample_target_points(target)
		var required_hits := clampi(min_hits_to_see, 1, target_points.size())
		
		# --- MIRROR RAYCAST ---
		
		# Outbound: Can I see you? (My Eye -> Your Points)
		var outbound_hits: int = 0
		for point in target_points:
			var query := PhysicsRayQueryParameters3D.create(eye, point, los_mask)
			query.exclude = [parent.get_rid(), target.get_rid()]
			if space_state.intersect_ray(query).is_empty():
				outbound_hits += 1
		
		# Inbound: Can you see me? (Your Eye -> My Points)
		var inbound_hits: int = 0
		for point in my_points:
			var query := PhysicsRayQueryParameters3D.create(target_eye, point, los_mask)
			query.exclude = [parent.get_rid(), target.get_rid()]
			if space_state.intersect_ray(query).is_empty():
				inbound_hits += 1
		
		# If EITHER perspective clears the obstacle threshold, both see each other
		var i_see_you : bool = outbound_hits >= required_hits
		var you_see_me: bool = inbound_hits >= required_hits
		
		hits[target] = (i_see_you or you_see_me)
	
	return hits


func get_camera_image() -> PackedFloat32Array:
	var img: Image = subviewport.get_texture().get_image()
	img.convert(Image.FORMAT_RGB8)
	var bytes := img.get_data()
	var pixel_floats := PackedFloat32Array()
	pixel_floats.resize(bytes.size()) # Pre-allocate memory
	for i in range(bytes.size()):
		pixel_floats[i] = bytes[i] / 255.0 # Normalization
	return pixel_floats


## Casts ego-centric 3D lidar rays and returns normalized distance values [0.0 to 1.0]
func get_lidar_state() -> PackedFloat32Array:
	var space_state := get_world_3d().direct_space_state
	var parent: Character = get_parent()
	var eye := global_position + parent.get_eye_level()
	var lidar_data = PackedFloat32Array()
	
	# Loop through each vertical ring (pitch)
	for pitch in lidar_pitch_rings:
		var pitch_rad = deg_to_rad(pitch)
		
		# Loop around the circle (azimuth)
		for i in range(lidar_ray_count):
			var azimuth = (float(i) / float(lidar_ray_count)) * TAU
			
			# Calculate local ray direction
			var local_dir = Vector3(
				cos(pitch_rad) * cos(azimuth),
				sin(pitch_rad),
				cos(pitch_rad) * sin(azimuth)
			).normalized()
			
			# Transform to global space relative to the agent's facing direction (ego-centric)
			var global_dir = parent.global_transform.basis * local_dir
			var end_pos = eye + (global_dir * vision_dist)
			
			# Set up ray query (excluding self)
			var query := PhysicsRayQueryParameters3D.create(eye, end_pos, lidar_mask)
			query.exclude = [parent.get_rid()]
			
			var result = space_state.intersect_ray(query)
			if result.is_empty():
				lidar_data.append(1.0) # 1.0 = Max distance (no hit)
			else:
				var hit_dist = eye.distance_to(result.position)
				lidar_data.append(hit_dist / vision_dist) # Normalized distance [0.0 to 1.0]
				
	return lidar_data
