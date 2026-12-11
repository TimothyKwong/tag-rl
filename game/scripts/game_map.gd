extends GridMap
class_name GameGridMap


## The time (in seconds) it takes for a single layer to complete its animation.
@export var transition_speed: float = 0.27
## The delay (in seconds) between each layer starting its animation.
@export var layer_delay: float = 0.12
## The vertical offset distance for the animation (how far down the floor drops).
@export var drop_distance: float = 10.0
## Controls speed of alternate tiles
@export var checkerboard_speed_multiplier: float = 0.75

# Cached grid data
var _min_grid: Vector3i
var _max_grid: Vector3i
var _center_cell: Vector3i
var _min_global: Vector3
var _max_global: Vector3
var _cached_map_cells: Dictionary = {}
var _diagonal_length: float


func _ready() -> void:
	_cache_map_properties()
	_cache_cell_layout()
	_cache_diagonal_length()


## Calculates and caches the map's grid size, center cell, and 3D boundaries.
## [b]Usage:[/b] Call this whenever a new map layout is generated or loaded.
func _cache_map_properties() -> void:
	var cells := get_used_cells()
	if cells.is_empty():
		return
	
	_min_grid = cells[0] #vector3i
	_max_grid = cells[0]
	for cell in cells:
		_min_grid = _min_grid.min(cell)
		_max_grid = _max_grid.max(cell)
	
	# Cache the center cell once
	_center_cell = Vector3i(
		int((_min_grid.x + _max_grid.x) / 2.0),
		cells[0].y, 
		int((_min_grid.z + _max_grid.z) / 2.0)
	)
	
	# Cache the global 3D boundaries once
	var min_pos := map_to_local(_min_grid)
	var max_pos := map_to_local(_max_grid)
	var half_cell = cell_size / 2.0
	
	min_pos -= Vector3(half_cell.x, half_cell.y, half_cell.z)
	max_pos += half_cell
	
	_min_global = to_global(min_pos)
	_max_global = to_global(max_pos)


## Stores the original map layout before running animatinos, so we can safely
## delete and recreate cells during transitions.
## WARNING: Update this whenever a new map (not obstacle) layout is generated.
func _cache_cell_layout() -> void:
	_cached_map_cells.clear()
	for cell in get_used_cells():
		_cached_map_cells[cell] = {
			"item": get_cell_item(cell),
			"orientation": get_cell_item_orientation(cell)
		}


func _cache_diagonal_length() -> void:
	var min_2d := Vector2(_min_global.x, _min_global.z)
	var max_2d := Vector2(_max_global.x, _max_global.z)
	_diagonal_length = min_2d.distance_to(max_2d)


func get_min_grid() -> Vector3i: 
	return _min_grid


func get_max_grid() -> Vector3i: 
	return _max_grid


## Returns the min global boundary coordinates of the map.
func get_min_global() -> Vector3: 
	return _min_global


## Returns the max global boundary coordinates of the map.
func get_max_global() -> Vector3: 
	return _max_global


func get_diagonal_length() -> float:
	return _diagonal_length


# --- ANIMATION LOGIC ---

var _active_tween: Tween = null
## The core engine that handles both setups cleanly
func _animate_floor_transition(is_rising: bool) -> void:
	# Kill the previous tween if it is still running
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()
	
	# Clean up any temporary meshes left over from previous animations
	for child in get_children():
		if child is MeshInstance3D:
			child.queue_free()
	
	# Determine the order of the waves (inside-out vs outside-in)
	var layers = _get_sorted_layers()
	if layers.is_empty():
		return
	
	if is_rising:
		clear() 
	else:
		layers.reverse() # Outside-in for dropping
	
	# Run all individual tile animations concurrently
	_active_tween = create_tween().set_parallel(true)
	
	# Process the map wave by wave, calculating base timing per layer
	for layer_index in range(layers.size()):
		var layer_cells = layers[layer_index]
		var delay = layer_index * layer_delay
		
		# Generate and configure individual temporary visual proxies for 
		# every cell in the layer
		for cell in layer_cells:
			var cell_data = _cached_map_cells[cell]
			var item_mesh = mesh_library.get_item_mesh(cell_data["item"])
			if not item_mesh:
				continue
			
			var proxy = MeshInstance3D.new()
			proxy.mesh = item_mesh
			add_child(proxy)
			
			# Define spatial boundaries for the start and end points of the movement
			var grid_pos = map_to_local(cell)
			var offset_pos = grid_pos - Vector3(0, drop_distance, 0)
			
			var start_pos = offset_pos if is_rising else grid_pos
			var target_pos = grid_pos if is_rising else offset_pos
			
			proxy.position = start_pos
			set_cell_item(cell, -1) # Clear the grid cell for the proxy duration
			
			# Establish base interpolation pacing and curves
			var current_speed: float = transition_speed
			var current_trans: int = Tween.TRANS_CUBIC
			var current_ease: int = Tween.EASE_OUT if is_rising else Tween.EASE_IN
			
			var cell_x = floori(cell.x)
			var cell_z = floori(cell.z)
			var is_even_tile: bool = abs(cell_x + cell_z) % 2 == 0
			
			# Desynchronize odd and even tiles to break up uniform layer clusters
			var individual_delay: float = delay
			if not is_even_tile:
				
				if is_rising:
					current_speed *= checkerboard_speed_multiplier
					individual_delay += (layer_delay * 0.5)
				else:
					current_speed *= (1.0 / checkerboard_speed_multiplier)
				
				current_trans = Tween.TRANS_QUART
			
			# Hide rising blocks at spawn distance until their individual movement 
			# timer starts
			if is_rising:
				proxy.visible = false
				var make_visible = func(node: MeshInstance3D): node.visible = true
				_active_tween.tween_callback(make_visible.bind(proxy))\
					.set_delay(individual_delay)
			
			# Execute the physical translation interpolation
			_active_tween.tween_property(proxy, "position", target_pos, current_speed)\
				.set_trans(current_trans)\
				.set_ease(current_ease)\
				.set_delay(delay)
			
			# Destroy temporary proxies and commit permanent grid changes upon completion
			var finalize_cell = func(node: MeshInstance3D, c: Vector3, data: Dictionary):
				if is_instance_valid(node):
					node.queue_free()
				if is_rising:
					set_cell_item(c, data["item"], data["orientation"])
					
			_active_tween.tween_callback(finalize_cell.bind(proxy, cell, cell_data))\
				.set_delay(delay + current_speed)
	
	#await tween.finished
	await _active_tween.finished


## Groups cell coordinates into concentric square rings expanding from the center.
func _get_sorted_layers() -> Array[Array]:
	var layers_dict = {}
	
	for cell in _cached_map_cells.keys():
		# Using Chebyshev distance ensures we get square "rings" expanding outwards
		var distance = max(abs(cell.x - _center_cell.x), abs(cell.z - _center_cell.z))
		if not layers_dict.has(distance):
			layers_dict[distance] = []
		layers_dict[distance].append(cell)
	
	var sorted_keys = layers_dict.keys()
	sorted_keys.sort()
	
	var sorted_layers: Array[Array] = []
	for key in sorted_keys:
		sorted_layers.append(layers_dict[key])
		
	return sorted_layers


## Triggers the rising animation.
func animate_floor_rise() -> void:
	await _animate_floor_transition(true)


## Triggers the dropping animation.
func animate_floor_drop() -> void:
	await _animate_floor_transition(false)
