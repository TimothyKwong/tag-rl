extends DirectionalLight3D
class_name GameLighting


## The time (in seconds) it takes for the lighting to complete its animation.
@export var transition_speed: float = 0.40
## For animations.
var _active_tween: Tween


func _ready() -> void:
	rotation_degrees.y = randf_range(0.0, 360.0)


func set_y_rotation(rot_deg: float, duration: float = transition_speed) -> void:
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()

	var target_rad := deg_to_rad(rot_deg)
	_active_tween = create_tween()
	_active_tween.set_ease(Tween.EASE_IN_OUT)
	_active_tween.set_trans(Tween.TRANS_SINE)
	_active_tween.tween_property(self, "rotation:y", target_rad, duration)
