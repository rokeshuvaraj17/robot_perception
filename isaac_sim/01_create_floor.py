
import omni.usd
from pxr import UsdGeom, Gf, UsdPhysics

# ==========================================
# 1. ACCESS THE STAGE
# ==========================================

stage = omni.usd.get_context().get_stage()

# ==========================================
# 2. CREATE THE FLOOR
# ==========================================

floor = UsdGeom.Cube.Define(stage, "/World/SSOL_Floor")

floor.CreateSizeAttr(1.0)

transform = UsdGeom.XformCommonAPI(floor)

# Dimensions: X, Y, Z
transform.SetScale(Gf.Vec3f(10.0, 10.0, 0.1))

# Position
transform.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.05))

# RGB color
floor.CreateDisplayColorAttr([
    Gf.Vec3f(0.9, 0.1, 0.1)
])

# Enable collision
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

print("SSOL floor created successfully!")

# ==========================================
# 3. CREATE THE WALL
# ==========================================

wall = UsdGeom.Cube.Define(stage, "/World/Wall_01")

wall.CreateSizeAttr(1.0)

wall_transform = UsdGeom.XformCommonAPI(wall)

# Dimensions
wall_transform.SetScale(Gf.Vec3f(0.2, 4.0, 2.5))

# Position
wall_transform.SetTranslate(Gf.Vec3d(0.0, -4.9, 1.25))

# Rotation
wall_transform.SetRotate(Gf.Vec3f(0, 0, 270))

# RGB color
wall.CreateDisplayColorAttr([
    Gf.Vec3f(0.6, 0.6, 0.6)
])

# Enable collision
UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

print("Wall created successfully!")

# ==========================================
# 4. CREATE THE PHYSICS SCENE
# ==========================================

if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):

    physics = UsdPhysics.Scene.Define(
        stage, "/World/PhysicsScene"
    )

    physics.CreateGravityDirectionAttr(
        Gf.Vec3f(0, 0, -1)
    )

    physics.CreateGravityMagnitudeAttr(9.81)

print("Physics scene available!")

# ==========================================
# 5. CREATE THE DYNAMIC CUBE
# ==========================================

cube = UsdGeom.Cube.Define(stage, "/World/Test_Cube")

cube.CreateSizeAttr(1.0)

cube_transform = UsdGeom.XformCommonAPI(cube)

# Position above the floor
cube_transform.SetTranslate(Gf.Vec3d(0, 0, 3.0))

# Enable collision
UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

# Enable rigid body dynamics
UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())

print("Test cube created successfully!")
print("Scene ready for simulation!")

# Set the cube's mass
mass_api = UsdPhysics.MassAPI.Apply(cube.GetPrim())
mass_api.CreateMassAttr(20.0)
