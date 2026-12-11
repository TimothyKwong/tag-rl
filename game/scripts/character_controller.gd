extends Node
class_name CharacterController


@export var character: Character

var _control_fn: Callable = Callable()
var _is_player_type: bool # Agent type (player, enemy)
var _input_dir: Vector2 = Vector2.ZERO
var ai_input_dir: Vector2 = Vector2.ZERO
var input_enabled: bool = true

# --- KEYBOARD INPUT STATE ---
var locked_input: Vector2 = Vector2.ZERO
var last_raw_input: Vector2 = Vector2.ZERO
var input_buffer_timer: float = 0.0


func _physics_process(delta: float) -> void:
	_input_dir = Vector2.ZERO
	
	if not character or not input_enabled:
		return
	
	if _control_fn.is_valid():
		_control_fn.call(delta)


func set_to_player() -> void:
	_is_player_type = true
	let_human_control()

func set_to_ai() -> void:
	_is_player_type = false
	let_ai_control()

func is_player() -> bool:
	return _is_player_type

func is_ai() -> bool:
	return not _is_player_type

func let_human_control() -> void:
	_control_fn = _player_control

func let_ai_control() -> void:
	_control_fn = _ai_control

func is_controlled_by_ai() -> bool:
	return _control_fn == _ai_control


func _player_control(_delta: float) -> void:
	_input_dir = Input.get_vector(
		GlobalConfig.MOVE_LEFT, 
		GlobalConfig.MOVE_RIGHT, 
		GlobalConfig.MOVE_UP, 
		GlobalConfig.MOVE_DOWN
	)

func _ai_control(_delta: float) -> void:
	_input_dir = ai_input_dir


func get_input_direction() -> Vector2:
	return _input_dir
