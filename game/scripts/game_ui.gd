extends Control
class_name GameUI


# External references
@export var world: GameWorld
@export var manager: GameManager
@export var character_manager: GameCharacterManager

# General ui settings and states
## Initial X,Y coordinate offset to set the starting position of the UI components
@export var ui_padding: Vector2 = Vector2(12.5,12.5)
## Vertical spacing between each UI component
@export var element_spacing: float = 10
## Font size of score, role, and pause menu
@export var label_font_size: int = 18
## Font size of action buttons
@export var button_font_size: int = 14

## Vertical stack holding every on-screen UI component (scoreboard, role, buttons)
var sidebar: VBoxContainer

var custom_normal_style: StyleBoxFlat
var custom_hover_style: StyleBoxFlat
var custom_active_style: StyleBoxFlat
var button_bg_color: Color = Color(0.1, 0.1, 0.1, 0.6)

# Action button settings
## UI button mapping: "Display Text": {"callback": Method, "key": KEY, "process_mode": Mode}
## The system builds layouts, hotkeys, and pause states from this dictionary.
var button_configs = {
	"Pause": {
		"callback": _on_pause_game_pressed,
		"key": KEY_ESCAPE,
		"process_mode": Node.PROCESS_MODE_ALWAYS
		},
	"New Game": {
		"callback": _on_new_game_pressed,
		"key": KEY_1,
		"process_mode": Node.PROCESS_MODE_PAUSABLE
		},
	"Change Map": {
		"callback": _on_change_map_pressed,
		"key": KEY_2,
		"process_mode": Node.PROCESS_MODE_PAUSABLE
		},
	"Change Role": {
		"callback": _on_change_role_pressed,
		"key": KEY_3,
		"process_mode": Node.PROCESS_MODE_PAUSABLE
		},
	"Respawn Agent": {
		"callback": _on_respawn_agent_pressed,
		"key": KEY_4,
		"process_mode": Node.PROCESS_MODE_PAUSABLE
		},
	}
var active_buttons = {}

# Role on-screen settings
const ROLE_PREFIX = "ROLE: "
var role_label: Label

# Scoreboard on-screen settings
var cached_player_color: Color = Color.WHITE
var cached_enemy_color: Color = Color.WHITE
var player_label: Label
var enemy_label: Label

# Pause on-screen setting
var pause_overlay: ColorRect = null
var pause_menu_stack: VBoxContainer = null

# Model selection settings
const MODEL_DIR := "res://models/"
var model_dropdown: OptionButton


## Configures and builds the entire gameplay user interface hierarchy.
##
## [b]Usage:[/b] Call during game initialization (like in [code]_ready()[/code])
## after roles and colors are determined. This forces the UI to process even when
## the main game tree is paused.
##
## [b]Parameters:[/b]
## - [param role_name]: The name string of the player's starting gameplay role.
## - [param player_color]: The visual [Color] theme used for the player's text and scoring.
## - [param enemy_color]: The visual [Color] theme used for the enemy's text and scoring.
func initialize_ui(role_name: String, player_color: Color, enemy_color: Color) -> void:
	# This forces this node and its layout containers to stay awake
	# For UI script to run even when the game tree is paused
	process_mode = Node.PROCESS_MODE_ALWAYS
	
	cached_player_color = player_color
	cached_enemy_color = enemy_color
	
	# Initialize and cache all shared styleboxes ONCE
	_initialize_shared_style()
	
	# Single vertical stack that lays out all components automatically
	sidebar = VBoxContainer.new()
	sidebar.position = ui_padding
	sidebar.add_theme_constant_override("separation", int(element_spacing))
	add_child(sidebar)
	
	# Ordered how it shows on-screen
	_setup_scoreboard_ui()
	_setup_role_ui(role_name, player_color)
	_setup_pause_ui()
	_setup_action_button_ui()
	_setup_model_dropdown_ui()


# --- UPDATES ---

func _process(_delta: float) -> void:
	_update_active_button_visuals()


## Refreshes the visual state of active buttons while their hotkey is held.
func _update_active_button_visuals() -> void:
	for text in button_configs:
		if text in active_buttons:
			_update_button_visuals_from_key(
				active_buttons[text],
				button_configs[text]["key"]
			)


# --- BUTTON STYLES ---

func _initialize_shared_style() -> void:
	# Action Buttons: Normal State
	custom_normal_style = StyleBoxFlat.new()
	custom_normal_style.bg_color = button_bg_color
	custom_normal_style.set_corner_radius_all(4)
	custom_normal_style.set_content_margin_all(8)
	
	# Action Buttons: Hover State
	custom_hover_style = custom_normal_style.duplicate() as StyleBoxFlat
	custom_hover_style.bg_color = Color(0.2, 0.2, 0.2, 0.8)
	custom_hover_style.set_border_width_all(2)
	custom_hover_style.border_color = Color.WHITE
	
	# Action Buttons: Active / Pressed / Focus State
	custom_active_style = StyleBoxFlat.new()
	custom_active_style.bg_color = Color.WHITE
	custom_active_style.set_corner_radius_all(4)
	custom_active_style.set_content_margin_all(8)


## General font settings for all on-screen text
func _apply_label_style(label: Label, text_color: Color, font_size: int) -> void:
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", text_color)


func _apply_action_button_theme(button: Button) -> void:
	# Define explicit text color behavior for every interaction state
	button.add_theme_font_size_override("font_size", button_font_size)
	button.add_theme_color_override("font_color", Color.WHITE)
	button.add_theme_color_override("font_hover_color", Color.WHITE)
	button.add_theme_color_override("font_focus_color", Color.BLACK)
	button.add_theme_color_override("font_pressed_color", Color.BLACK)
	
	# Override Godot's display pipeline styles using the cached instances
	button.add_theme_stylebox_override("normal", custom_normal_style)
	button.add_theme_stylebox_override("hover", custom_hover_style)
	button.add_theme_stylebox_override("pressed", custom_active_style)
	button.add_theme_stylebox_override("focus", custom_active_style)


func _update_button_visuals_from_key(button: Button, keycode: Key) -> void:
	if not button: return
	
	if Input.is_key_pressed(keycode):
		button.add_theme_stylebox_override("normal", custom_active_style)
		button.add_theme_color_override("font_color", Color.BLACK)
	else:
		button.add_theme_stylebox_override("normal", custom_normal_style)
		button.add_theme_color_override("font_color", Color.WHITE)


# --- ON-SCREEN UI ---

## Initializes and layouts the scoreboard component.
##
## Sets up a vertical stack with styled text labels for both player and enemy
## scores, adds it to the sidebar, and resets the starting scores to 0.
func _setup_scoreboard_ui() -> void:
	var scoreboard_container = VBoxContainer.new()
	scoreboard_container.add_theme_constant_override("separation", 4)
	
	# Create Player/Enemy Label
	player_label = Label.new()
	_apply_label_style(player_label, cached_player_color, label_font_size)
	scoreboard_container.add_child(player_label)
	
	enemy_label = Label.new()
	_apply_label_style(enemy_label, cached_enemy_color, label_font_size)
	scoreboard_container.add_child(enemy_label)
	
	sidebar.add_child(scoreboard_container)
	set_scoreboard_text(0, 0)


## Updates the scores displayed on the screen.
func set_scoreboard_text(player_val: int = 0, enemy_val: int = 0) -> void:
	if not player_label or not enemy_label:
		push_warning("[GameUI] Player or enemy label are not initialized.")
		return
	player_label.text = "PLAYER: %d" % [player_val]
	enemy_label.text = "ENEMY: %d" % [enemy_val]


## Creates and sets up the player's role label if it doesn't exist yet.
##
## [b]Parameters:[/b]
## - [param role]: The name string of the assigned role.
## - [param color]: The [Color] used to style the role text.
func _setup_role_ui(role: String, color: Color) -> void:
	# Only run once to instantiate and configure `role_label`
	if role_label: return
	
	role_label = Label.new()
	set_role_text(role)
	_apply_label_style(role_label, color, label_font_size)
	
	# Reserve the width of the longest role so the sidebar never resizes
	var font := role_label.get_theme_font("font")
	var longest := ROLE_PREFIX + "RUNNING"   # <- match the exact text your roles display
	role_label.custom_minimum_size.x = font.get_string_size(
		longest, HORIZONTAL_ALIGNMENT_LEFT, -1, label_font_size
	).x
	
	sidebar.add_child(role_label)


## Sets the text of the player's role label.
##
## [b]Parameters:[/b]
## - [param role]: The text name of the role to display.
func set_role_text(role: String) -> void:
	if not role_label:
		push_warning("[GameUI] Role text failed to set, verify role_label instantiation.
					Instantiate role_label using _setup_role_ui().")
		return
	
	role_label.text = ROLE_PREFIX + role


## Creates, styles, and connects the action buttons.
## Loops through your button configurations to set up their text, pause behavior,
## hotkey shortcut, and connects what function runs when clicked or key-pressed.
## [b]Note:[/b] PAUSABLE buttons ignore their shortcut while the game is paused.
func _setup_action_button_ui() -> void:
	var button_container = VBoxContainer.new()
	button_container.add_theme_constant_override("separation", int(element_spacing))
	
	for text in button_configs:
		var btn = Button.new()
		btn.text = text
		btn.focus_mode = Control.FOCUS_NONE
		btn.process_mode = button_configs[text]["process_mode"]
		_apply_action_button_theme(btn)
		
		# Hotkey: replaces manual _unhandled_input key handling
		var key_event := InputEventKey.new()
		key_event.keycode = button_configs[text]["key"]
		btn.shortcut = Shortcut.new()
		btn.shortcut.events = [key_event]
		btn.shortcut_feedback = false   # <- no pressed flash on hotkey
		
		btn.pressed.connect(button_configs[text]["callback"])
		button_container.add_child(btn) # <- Adds button on screen
		active_buttons[text] = btn
		
	sidebar.add_child(button_container)


## Creates the full pause menu overlay and popup card.
## Creates a dark, semi-transparent fullscreen backdrop that is hidden by default.
## Inside it, centers a styled menu box with rounded corners, a thin border, a
## large "PAUSED" header, and instructions on how to resume.
func _setup_pause_ui() -> void:
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	
	# Full-screen dark background backdrop
	pause_overlay = ColorRect.new()
	pause_overlay.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	pause_overlay.color = Color(0.0, 0.0, 0.0, 0.65)
	pause_overlay.visible = false
	add_child(pause_overlay)
	
	# Centering container to hold our stylized menu card
	var center_allocator = CenterContainer.new()
	center_allocator.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	pause_overlay.add_child(center_allocator)
	
	# Clean background box card for the text content
	var card_panel = PanelContainer.new()
	var card_style = StyleBoxFlat.new()
	card_style.bg_color = Color(0.12, 0.12, 0.12, 0.9)
	card_style.set_corner_radius_all(8)
	card_style.set_content_margin_all(24)
	card_style.set_border_width_all(1)
	card_style.border_color = Color(0.3, 0.3, 0.3, 1.0)
	card_panel.add_theme_stylebox_override("panel", card_style)
	center_allocator.add_child(card_panel)
	
	# Vertical layout stack for title and subtitle
	var label_stack = VBoxContainer.new()
	label_stack.add_theme_constant_override("separation", 10)
	card_panel.add_child(label_stack)
	pause_menu_stack = label_stack
	
	# Title Text
	var title = Label.new()
	title.text = "Paused"
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_apply_label_style(title, Color.WHITE, label_font_size * 2)
	label_stack.add_child(title)
	
	# Subtitle Text
	var subtitle = Label.new()
	var pause_key: String = OS.get_keycode_string(button_configs["Pause"]["key"])
	subtitle.text = "Press %s to resume" % pause_key
	subtitle.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_apply_label_style(subtitle, Color(0.6, 0.6, 0.6, 1.0), int(label_font_size * 0.75))
	label_stack.add_child(subtitle)
	
	# Pause button in pause menu
	var overlay_resume_btn = Button.new()
	overlay_resume_btn.text = "Resume"
	overlay_resume_btn.focus_mode = Control.FOCUS_NONE
	overlay_resume_btn.process_mode = Node.PROCESS_MODE_ALWAYS
	_apply_action_button_theme(overlay_resume_btn)
	overlay_resume_btn.pressed.connect(_on_pause_game_pressed)
	label_stack.add_child(overlay_resume_btn)


## Creates the model selection dropdown below the action buttons.
## Lists every .onnx file in [constant MODEL_DIR] and loads the first one by default.
func _setup_model_dropdown_ui() -> void:
	model_dropdown = OptionButton.new()
	model_dropdown.focus_mode = Control.FOCUS_NONE
	model_dropdown.process_mode = Node.PROCESS_MODE_PAUSABLE
	_apply_action_button_theme(model_dropdown)
	
	# 1. Centered text
	model_dropdown.alignment = HORIZONTAL_ALIGNMENT_CENTER
	# 2. No white "pressed" look when opened (keeps the hover style instead)
	model_dropdown.add_theme_stylebox_override("pressed", custom_hover_style)
	model_dropdown.add_theme_color_override("font_pressed_color", Color.WHITE)
	# 3. Same font size in the opened list as the buttons
	var popup := model_dropdown.get_popup()
	popup.add_theme_font_size_override("font_size", button_font_size)
	# 4. Rounded list background
	var popup_panel := custom_normal_style.duplicate() as StyleBoxFlat
	popup_panel.bg_color = Color(0.1, 0.1, 0.1, 0.9) # <- More opaque so the game doesn't show through
	popup.add_theme_stylebox_override("panel", custom_normal_style)
	popup.transparent_bg = true # <- Hides the square corners behind the rounded panel
	# 5. Hovered item: white border outline, like hovering a button
	popup.add_theme_stylebox_override("hover", custom_hover_style)
	popup.add_theme_color_override("font_color", Color.WHITE)
	popup.add_theme_color_override("font_hover_color", Color.WHITE)
	
	model_dropdown.item_selected.connect(func(index: int):
		load_model(model_dropdown.get_item_text(index))
	)
	sidebar.add_child(model_dropdown)
	
	var models := list_models()
	if models.is_empty():
		model_dropdown.text = "No models" # <- Label only; the list stays empty
		push_warning("[GameUI] No models found in %s." % MODEL_DIR)
		return
	
	for model_name in models:
		model_dropdown.add_item(model_name)
	load_model(models[0]) # <- Default model

## Model names for the dropdown, e.g. ["baseline", "wm"]
func list_models() -> PackedStringArray:
	var names := PackedStringArray()
	for f in DirAccess.get_files_at(MODEL_DIR):
		if f.ends_with(".onnx"):
			names.append(f.get_basename())
	return names

## Sends the chosen model and its config to the browser's ONNX runtime.
func load_model(model_name: String) -> void:
	if not OS.has_feature("web"):
		return # desktop keeps using PolicyRunner
	var bytes := FileAccess.get_file_as_bytes(MODEL_DIR + model_name + ".onnx")
	var cfg := FileAccess.get_file_as_string(MODEL_DIR + model_name + ".json")
	JavaScriptBridge.eval("window.ortLoadModelBytes(%s, %s, %s)" % [
		JSON.stringify(model_name),
		JSON.stringify(Marshalls.raw_to_base64(bytes)),
		JSON.stringify(cfg),
	])


# --- ACTION BUTTON OPERATIONS ---

## True while a map change, new game or respawn sequence is running.
## Action presses are ignored until it finishes, so transitions can't overlap.
var _is_transitioning: bool = false


## Waits for the longest of the floor and obstacle animations.
## The tracker tween pauses while the game is paused.
##
## [b]Parameters:[/b]
## - [param is_dropping]: [code]true[/code] for obstacles dropping in,
##   [code]false[/code] for obstacles rising out.
func _wait_for_transitions(animations: Array[Callable]) -> void:
	var state := {"remaining": animations.size()}   # dict, so lambdas share it
	for anim in animations:
		(func():
			await anim.call()
			state.remaining -= 1
		).call()
	while state.remaining > 0:
		await get_tree().process_frame


## Runs the full map transition: obstacles and floor out, then lighting,
## obstacles and floor in. Does not activate agents; the caller decides when.
func _run_map_transition() -> void:
	# 1. deactivate agents
	world.deactivate_agents()
	
	# 2. animate obstacle up (out)
	# 3. animate map down (out)
	await _wait_for_transitions([world.animate_out_old_obstacles, world.animate_floor_drop])
	
	# 4. animate obstacle down (in)
	# 5. animate map up (in)
	world.animate_new_lighting()
	await _wait_for_transitions([world.animate_in_new_obstacles, world.animate_floor_rise])
	
	# Let the floor colliders settle before anything raycasts against them
	#await get_tree().physics_frame


## Swaps obstacles only: old obstacles rise out, new obstacles drop in.
## The floor stays in place. Does not activate agents; the caller decides when.
func _run_obstacle_transition() -> void:
	# 1. deactivate agents
	world.deactivate_agents()
	
	# 2. animate obstacle up (out)
	await world.animate_out_old_obstacles()
	
	# 3. animate obstacle down (in)
	await world.animate_in_new_obstacles()


func _on_change_map_pressed() -> void:
	if _is_transitioning:
		return
	_is_transitioning = true
	
	await _run_obstacle_transition()
	
	# 4. activate agents
	await world.settle_agents()
	world.activate_agents()
	
	_is_transitioning = false


## When pressed, flips the role of all active agents on the map.
func _on_change_role_pressed() -> void:
	character_manager.set_new_role()
	character_manager.emit_player_role()


## When pressed, respawn agents at a random location in the map.
func _on_respawn_agent_pressed() -> void:
	if _is_transitioning:
		return
	_is_transitioning = true
	
	world.deactivate_agents()
	await world.respawn_agents(true)
	await world.settle_agents()
	world.activate_agents()
	
	_is_transitioning = false


## When pressed, changes map, obstacles, and agents' position.
func _on_new_game_pressed() -> void:
	if _is_transitioning:
		return
	_is_transitioning = true
	
	await _run_map_transition()
	manager.reset_score()
	
	await world.respawn_agents(true)
	await world.settle_agents()
	world.activate_agents()
	
	_is_transitioning = false


## Internal handler that flips the current tree state (bound to your button)
func _on_pause_game_pressed() -> void:
	if not pause_overlay:
		return
	
	var is_paused : bool = !get_tree().paused
	get_tree().paused = is_paused
	pause_overlay.visible = is_paused
	
	var pause_btn = active_buttons.get("Pause") as Button
	if pause_btn:
		pause_btn.text = "Resume" if is_paused else "Pause"
