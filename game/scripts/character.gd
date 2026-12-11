## Philosophy: The movement system prioritizes fluid, flow-based gameplay.

extends CharacterBody3D
class_name Character


# --- SIGNALS ---
signal tagged(subject: Character, target: Character)

# --- NODE REFERENCES ---
@export var mesh_node: MeshInstance3D
@export var controller: CharacterController
@export var aicontroller: AIController3D
@export var tag_detector: Area3D
@export var perception: CharacterPerception
@export var collision_node: CollisionShape3D
@export_flags_3d_physics var obstacle_mask: int = 1 << 2  # layer 3 = obstacles

# --- CONSTANTS ---
const ROTATION_45_RAD = deg_to_rad(45.0)

# --- GENERAL MOVEMENT ---
## The absolute fastest speed (meters per second) the agent can reach.
@export_range(1.0, 10.0, 0.01) var MAX_SPEED: float = 6.17
## How many seconds it takes for the agent to accelerate from a standstill to 
## [member MAX_SPEED].
@export_range(0.01, 10.0, 0.01) var TIME_TO_MAX_SPEED: float = 0.225
## The braking force applied when coasting (movement keys are not pressed).
## Higher values allow instant stopping. Lower values allow coasting.
@export_range(0.01, 100.0, 0.01) var AGENT_DECELERATION: float = 22.5
## How fast the agent snaps to a new input direction while running.
## GRIP_SPEED ≥ ticks_per_second / (1 + speed / MAX_SPEED)
## Instant at every speed, including from a standstill: GRIP_SPEED ≥ 60.
## Instant only at full speed: GRIP_SPEED ≥ 30.
@export_range(1.0, 100.0, 0.01) var GRIP_SPEED: float = 45.0

# --- AGENT STATE ---
@export var _player_cull_mask: int = 2
@export var _enemy_cull_mask: int = 3
var spawn_position: Vector3
var heading: Vector2 # [cosine, sine]
var role: int        # Agent role (chasing=0, running=1) [global_config.gd]
var color: Color
var size: Vector3: 
	get: return mesh_node.get_aabb().size
var source_scene: PackedScene

var decision_velocity: Vector3 = Vector3.ZERO
var decision_frame: int = 0

var facing_dir: Vector3 = Vector3.FORWARD
# Set by the world when this agent goes out of bounds; consumed by get_reward()
var fell: bool = false

# --- PHYSICS STATE ---
var gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity")
var gravity_multiplier: float = 1.2
var push_force: float:
	get: return MAX_SPEED / TIME_TO_MAX_SPEED


## Run this to initialize agent (init / constructor)
func setup(new_role: int, new_color: Color, is_player: bool) -> void:
	set_role(new_role)
	set_color(new_color)
	add_to_group("agents")
	
	if is_player:
		# Set agent's type
		controller.set_to_player()
		
		add_to_group("player")
		
		# Set agent's visual layer for line of sight
		mesh_node.set_layer_mask_value(1, false)
		mesh_node.set_layer_mask_value(_player_cull_mask, true)
	else:
		# Set agent's role
		controller.set_to_ai()
		
		add_to_group("enemy")
		
		# Set agent's visual layer for line of sight
		mesh_node.set_layer_mask_value(1, false)
		mesh_node.set_layer_mask_value(_enemy_cull_mask, true)
	
	# Set source scene
	if scene_file_path:
		source_scene = load(scene_file_path)
	
	# Set cull mask for RL camera
	var my_layer := _player_cull_mask if is_player else _enemy_cull_mask
	perception.rl_camera.cull_mask = (1 << 0) | (1 << (my_layer - 1))


func _ready() -> void:
	# Rather than using physics collsion to trigger a tagged state, an Area3D is 
	# used instead. This prevents 'opposite' collision physics from happening 
	# when a moving agent lands on top of another moving agent. Or at least that 
	# is the motivation.
	tag_detector.area_entered.connect(_check_tag_collisions)


# --- CORE MOVEMENT PHYSICS ---

func _physics_process(delta: float) -> void:
	_process_movement(delta)
	_check_body_collisions()


func _process_movement(delta: float) -> void:
	
	var input_direction := controller.get_input_direction()
	var move_direction := Vector3(input_direction.x, 0.0, input_direction.y)\
						.rotated(Vector3.UP, ROTATION_45_RAD)\
						.normalized()
	
	# --- APPLY GRAVITY & MODIFIERS ---
	if not is_on_floor():
		velocity.y -= gravity * delta * gravity_multiplier
	elif is_on_floor():
		velocity.y = 0.0
	
	# --- MOVEMENT LOGIC ---
	var h_vel := Vector3(velocity.x, 0.0, velocity.z)
	
	if move_direction != Vector3.ZERO:
		# --- TURNING / CORNERING / REDIRECTION LOGIC ---
		var current_speed := h_vel.length()
		var target_dir := move_direction
		var norm_facing := facing_dir.normalized()
		var blend := clampf(GRIP_SPEED * (1.0 + current_speed / MAX_SPEED) * delta, 0.0, 1.0)
		var arc := Quaternion(norm_facing, target_dir)
		facing_dir = (Quaternion.IDENTITY.slerp(arc, blend) * norm_facing).normalized()
		current_speed = move_toward(current_speed, MAX_SPEED, push_force * delta)
		h_vel = facing_dir * current_speed
		
		# --- ACCELERATION LOGIC ---
		if current_speed <= MAX_SPEED:
			var target_vel := move_direction * MAX_SPEED
			var delta_vel := push_force * delta
			h_vel = h_vel.move_toward(target_vel, delta_vel)
	else:
		# --- COASTING / STOPPING LOGIC ---
		h_vel = h_vel.move_toward(Vector3.ZERO, AGENT_DECELERATION * delta)
	
	velocity.x = h_vel.x
	velocity.z = h_vel.z
	move_and_slide()

	# --- UPDATE STATE VARIABLES ---
	heading = Vector2(facing_dir.x, -facing_dir.z)


# --- GAMEPLAY INTERACTIONS ---

## Checks for physical collisions between characters.
## Used to detect when this character physically bumps into or blocks another 
## [Character].
func _check_body_collisions() -> void:
	for i in get_slide_collision_count():
		var collision = get_slide_collision(i)
		var collider = collision.get_collider()
		if collider is Character:
			# Godot handles the solid bounce/block automatically.
			# Add extra physics forces here.
			pass


## Emits a signal [signal tagged] when an [Area3D] overlaps with another agent's hitbox.
func _check_tag_collisions(other_area: Area3D) -> void:
	var other_agent = other_area.get_parent()
	if other_agent is Character:
		tagged.emit(self, other_agent)


## Teleports the agents to a specified global position.
func teleport_to(pos: Vector3) -> void:
	velocity = Vector3.ZERO
	decision_velocity = Vector3.ZERO
	global_position = pos


# --- CHARACTER ATTRIBUTES ---

## Sets the agent's role. Get role value from [enum EntityRole].
func set_role(new_role: int) -> void:
	role = new_role


## Sets the object's mesh color.
func set_color(new_color: Color) -> void:
	var mat = mesh_node.get_active_material(0).duplicate() as StandardMaterial3D
	mesh_node.set_surface_override_material(0, mat)
	mat.albedo_color = new_color
	color = new_color


## Returns the local offset height representing the agent's eye level.
func get_eye_level() -> Vector3:
	return Vector3(0.0, size.y / 2.0, 0.0)


# --- CHARACTER RL ATTRIBUTES ---

func get_decision_acceleration() -> Vector3:
	var frames := Engine.get_physics_frames() - decision_frame
	if frames <= 0:
		return Vector3.ZERO
	var dt := frames * get_physics_process_delta_time()
	var dv := (velocity - decision_velocity) / MAX_SPEED
	return dv / dt

func update_decision_velocity() -> void:   # called from set_action
	decision_velocity = velocity
	decision_frame = Engine.get_physics_frames()
