//! A GPU-bound scene whose render thread also has a lot of work every frame.
//!
//! The GPU blends many full-screen layers, so it takes longer than the CPU to
//! finish a frame. Thousands of rotating cubes that cast shadows keep the render
//! thread busy at the same time.
//!
//! When the GPU is the bottleneck, the frame time should be close to the time
//! the GPU spends on a frame: the render thread prepares the next frame while
//! the GPU is still drawing the last one. If the render thread instead waits
//! for the GPU before doing its work, the GPU sits idle for that long every
//! frame and the frame time rises by the same amount.
//!
//! [`SwapChainAcquireMode`] decides which of the two happens, as acquiring the
//! window's next swap chain texture is what waits for the GPU. Pass
//! `--switch-every 5` to switch between the modes every five seconds and log the
//! frame time of each.
//!
//! To measure performance realistically, run this with the `stress-test` profile:
//! `cargo run --profile stress-test --example cpu_gpu_overlap`
//!
//! See `cargo run --profile stress-test --example cpu_gpu_overlap -- --help`
//! for more options.

use argh::FromArgs;
use bevy::{
    light::{NotShadowCaster, NotShadowReceiver},
    prelude::*,
    render::view::SwapChainAcquireMode,
    window::{PresentMode, WindowResolution},
    winit::WinitSettings,
};

#[derive(FromArgs, Resource)]
/// `cpu_gpu_overlap` stress test
struct Args {
    /// how many full-screen layers the GPU blends each frame. More layers take more GPU time.
    #[argh(option, default = "150")]
    layers: usize,

    /// how many rotating cubes to draw. More cubes give the render thread more work.
    #[argh(option, default = "40_000")]
    cubes: usize,

    /// whether to wait for vertical sync.
    #[argh(switch)]
    vsync: bool,

    /// whether to start with `SwapChainAcquireMode::Early` instead of `Late`.
    #[argh(switch)]
    early_acquire: bool,

    /// if above zero, switch between early and late acquiring every this many seconds.
    #[argh(option, default = "0.0")]
    switch_every: f32,

    /// seconds between reports of the average frame time.
    #[argh(option, default = "2.0")]
    report_every: f32,
}

fn main() {
    // `from_env` panics on the web
    #[cfg(not(target_family = "wasm"))]
    let args: Args = argh::from_env();
    #[cfg(target_family = "wasm")]
    let args = Args::from_args(&[], &[]).unwrap();

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                present_mode: if args.vsync {
                    PresentMode::AutoVsync
                } else {
                    PresentMode::AutoNoVsync
                },
                resolution: WindowResolution::new(1920, 1080).with_scale_factor_override(1.0),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(WinitSettings::continuous())
        .insert_resource(if args.early_acquire {
            SwapChainAcquireMode::Early
        } else {
            SwapChainAcquireMode::Late
        })
        .insert_resource(args)
        .add_systems(Startup, setup)
        .add_systems(Update, (rotate_cubes, report_frame_time))
        .run();
}

#[derive(Component)]
struct Cube;

/// Distance between neighboring cubes.
const SPACING: f32 = 1.5;

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    warn!(include_str!("warning_string.txt"));

    // The cubes, on a square grid.
    let side = (args.cubes as f32).sqrt().ceil() as usize;
    let half = (side as f32 - 1.0) * SPACING / 2.0;
    let cube_mesh = meshes.add(Cuboid::from_length(1.0));
    let cube_material = materials.add(Color::srgb(0.8, 0.7, 0.6));
    commands.spawn_batch((0..args.cubes).map(move |i| {
        let (x, z) = ((i % side) as f32, (i / side) as f32);
        (
            Mesh3d(cube_mesh.clone()),
            MeshMaterial3d(cube_material.clone()),
            Transform::from_xyz(x * SPACING - half, 0.0, z * SPACING - half),
            Cube,
        )
    }));

    // The ground the cubes cast their shadows on.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(1.0, 1.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.5, 0.3))),
        Transform::from_xyz(0.0, -0.5, 0.0).with_scale(Vec3::splat(2.0 * half + 10.0)),
    ));

    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(1.0, 2.0, 0.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // The camera, with the full-screen layers just in front of it. Each layer
    // covers the whole view and is blended over everything behind it, so the
    // GPU shades every pixel once per layer.
    let layer_mesh = meshes.add(Rectangle::new(4.0, 4.0));
    let layer_material = materials.add(StandardMaterial {
        base_color: Color::srgba(0.6, 0.7, 1.0, 0.002),
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    commands
        .spawn((
            Camera3d::default(),
            Transform::from_xyz(0.0, half * 0.6 + 10.0, half * 1.2 + 10.0)
                .looking_at(Vec3::ZERO, Vec3::Y),
        ))
        .with_children(|camera| {
            for i in 0..args.layers {
                camera.spawn((
                    Mesh3d(layer_mesh.clone()),
                    MeshMaterial3d(layer_material.clone()),
                    Transform::from_xyz(0.0, 0.0, -0.5 - i as f32 * 0.001),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            }
        });
}

fn rotate_cubes(time: Res<Time>, mut cubes: Query<&mut Transform, With<Cube>>) {
    let rotation = Quat::from_rotation_y(time.delta_secs());
    cubes
        .par_iter_mut()
        .for_each(|mut transform| transform.rotate(rotation));
}

#[derive(Default)]
struct FrameTimes {
    /// Seconds since the acquire mode last changed.
    in_mode: f32,
    /// Seconds and frames measured since the last report.
    elapsed: f32,
    frames: u32,
}

/// Seconds left out after switching modes, while the frames already in flight
/// finish.
const SETTLE_SECONDS: f32 = 0.5;

/// Logs the average frame time over the last [`Args::report_every`] seconds,
/// and switches the acquire mode every [`Args::switch_every`] seconds.
fn report_frame_time(
    time: Res<Time<Real>>,
    args: Res<Args>,
    mut mode: ResMut<SwapChainAcquireMode>,
    mut times: Local<FrameTimes>,
) {
    let delta = time.delta_secs();
    times.in_mode += delta;
    if times.in_mode > SETTLE_SECONDS {
        times.elapsed += delta;
        times.frames += 1;
    }

    let switch = args.switch_every > 0.0 && times.in_mode >= args.switch_every;
    if (times.elapsed >= args.report_every || switch) && times.frames > 0 {
        info!(
            "{:?} acquire: frame time {:.2} ms ({} frames)",
            *mode,
            times.elapsed * 1000.0 / times.frames as f32,
            times.frames
        );
        times.elapsed = 0.0;
        times.frames = 0;
    }
    if switch {
        *mode = match *mode {
            SwapChainAcquireMode::Late => SwapChainAcquireMode::Early,
            SwapChainAcquireMode::Early => SwapChainAcquireMode::Late,
        };
        times.in_mode = 0.0;
    }
}
