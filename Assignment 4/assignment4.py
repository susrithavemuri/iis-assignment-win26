"""Assignment 4 - Physical Body: numerical solutions (Parts 2-4)."""
import numpy as np

np.set_printoptions(precision=4, suppress=True)
g = 9.81
L1, L2, Lg = 0.45, 0.40, 0.12
m1, m2, mg_, m_base = 3.0, 2.0, 0.5, 25.0
r_w = 0.10
SH_OFF = np.array([0.15, 0.45])           # shoulder offset from base centre


def shoulder(xb):
    return np.array([xb, 0.0]) + SH_OFF


# ---------------- E5 forward kinematics ----------------
def fk(xb, q):
    q1, q2, q3 = q
    xs, ys = shoulder(xb)
    x = xs + L1*np.cos(q1) + L2*np.cos(q1+q2) + Lg*np.cos(q1+q2+q3)
    y = ys + L1*np.sin(q1) + L2*np.sin(q1+q2) + Lg*np.sin(q1+q2+q3)
    return np.array([x, y, q1+q2+q3])


def jacobian(q):
    q1, q2, q3 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1+q2), np.cos(q1+q2)
    s123, c123 = np.sin(q1+q2+q3), np.cos(q1+q2+q3)
    return np.array([
        [-L1*s1 - L2*s12 - Lg*s123, -L2*s12 - Lg*s123, -Lg*s123],
        [ L1*c1 + L2*c12 + Lg*c123,  L2*c12 + Lg*c123,  Lg*c123],
        [1, 1, 1]])


# ---------------- E6 inverse kinematics ----------------
def ik_horizontal(xb, target, elbow_up=True):
    """Wrist-point IK with phi_g = 0. Returns None if unreachable."""
    xs, ys = shoulder(xb)
    xw, yw = target[0] - Lg, target[1]
    dx, dy = xw - xs, yw - ys
    d2 = dx**2 + dy**2
    c2 = (d2 - L1**2 - L2**2) / (2*L1*L2)
    if abs(c2) > 1:
        return None, np.sqrt(d2)
    q2 = -np.arccos(c2) if elbow_up else np.arccos(c2)
    q1 = np.arctan2(dy, dx) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = -(q1 + q2)
    return np.array([q1, q2, q3]), np.sqrt(d2)


deg = np.degrees
print("=== E5: FK check at q=[30,-45,15] deg, base 0.30 ===")
print(fk(0.30, np.radians([30, -45, 15])))

print("\n=== E6: Inverse kinematics ===")
tgt = (1.48, 0.82)
xs, ys = shoulder(0.30)
d = np.hypot(tgt[0]-Lg-xs, tgt[1]-ys)
print(f"Base 0.30: wrist target ({tgt[0]-Lg:.2f},{tgt[1]:.2f}), shoulder ({xs:.2f},{ys:.2f})")
print(f"  required shoulder-wrist distance = {d:.4f} m ; max reach L1+L2 = {L1+L2:.2f} m"
      f" -> {'reachable' if d <= L1+L2 else 'NOT reachable'}")
q_sol, d2 = ik_horizontal(0.55, tgt)
print(f"Base 0.55: distance = {d2:.4f} m (reachable)")
print(f"  q1,q2,q3 [deg] = {deg(q_sol)}   [rad] = {q_sol}")
print("  FK check:", fk(0.55, q_sol))

print("\n=== E7: Jacobian and joint velocities at E6 configuration ===")
J = jacobian(q_sol)
print("J =\n", J)
print("det(J) =", np.linalg.det(J))
xdot = np.array([0.15, 0.0, 0.0])
qdot = np.linalg.solve(J, xdot)
print("qdot [rad/s] =", qdot, "  [deg/s] =", deg(qdot))

print("\n=== E8: Singularity / base compensation ===")
milk2 = (1.67, 0.45)
xs, ys = shoulder(0.30)
reach_max = L1 + L2 + Lg
print(f"Base 0.30: shoulder x = {xs:.2f}; fully stretched TCP x = {xs+reach_max:.2f} m < 1.67 m -> unreachable")
xs55 = shoulder(0.55)[0]
print(f"Base 0.55: shoulder x = {xs55:.2f}; stretched TCP x = {xs55+reach_max:.2f} m = 1.67 m  -> exactly stretched")
q_sing = np.zeros(3)
Js = jacobian(q_sing)
print("J(q=0) =\n", Js, "\ndet(J(0)) =", np.linalg.det(Js))
print("  (det J = L1*L2*sin(q2)*Lg*... -> analytic: det = L1*L2*sin(q2))")
# Velocity capability: J rows 1-2 at q=0
print("  Row x of J at q=0:", Js[0], " -> x-velocity of TCP is zero for any qdot")
# base compensation with q2=-45, phi=0, target 1.67,0.45
q_c, dd = ik_horizontal(0.30, milk2)            # unreachable at 0.30
dist = np.sqrt(L1**2 + L2**2 + 2*L1*L2*np.cos(np.radians(45)))
q2c = np.radians(-45)
wrist = np.array([milk2[0]-Lg, milk2[1]])
q1c = 0.0 - np.arctan2(L2*np.sin(q2c), L1 + L2*np.cos(q2c))   # wrist at shoulder height
xs_req = wrist[0] - dist
xb_req = xs_req - SH_OFF[0]
dxb = xb_req - 0.30
dphi = dxb / r_w
print(f"q2=-45 deg: shoulder-wrist dist = {dist:.4f} m, q1 = {deg(q1c):.2f} deg, q3 = {deg(-(q1c+q2c)):.2f} deg")
print(f"  required shoulder x = {xs_req:.4f}, base x = {xb_req:.4f} m")
print(f"  Delta x_base = {dxb:.4f} m ; Delta phi_w = {dphi:.4f} rad = {deg(dphi):.2f} deg")
print("  FK check:", fk(xb_req, [q1c, q2c, -(q1c+q2c)]))

print("\n=== E9: Base dynamics ===")
m_tot = m_base + m1 + m2 + mg_
a = 0.8
F = m_tot*a
print(f"m_total = {m_tot} kg ; F_wheel = {F:.2f} N ; tau_w = {F*r_w:.3f} N m")

print("\n=== E10: Static gravity torques at q=0 (point masses) ===")
tg1 = g*(m1*L1 + m2*(L1+L2) + mg_*(L1+L2+Lg))
tg2 = g*(m2*L2 + mg_*(L2+Lg))
tg3 = g*(mg_*Lg)
print(f"tau_g = [{tg1:.3f}, {tg2:.3f}, {tg3:.3f}] N m")

print("\n=== E11: Dynamic elbow torque ===")
I22 = m2*L2**2 + mg_*(L2+Lg)**2
tau2 = I22*1.5 + tg2
print(f"I22 = {I22:.4f} kg m^2 ; I22*qdd2 = {I22*1.5:.4f} ; tau2 = {tau2:.3f} N m")

print("\n=== E12: Minimum grip force (dry) ===")
m, ay, mu = 1.06, 2.0, 0.35
W = m*(g+ay)
Fmin = W/(2*mu)
print(f"m(g+a) = {W:.3f} N ; F_n,min = {Fmin:.3f} N per finger")

print("\n=== E13: Corridor ===")
k, dmax, wm = 800.0, 0.030, 0.08
Fmax = k*dmax
dmin = Fmin/k
print(f"F_n,max = {Fmax:.1f} N ; corridor [{Fmin:.2f}, {Fmax:.2f}] N")
print(f"indentation window [{dmin*1000:.2f}, {dmax*1000:.1f}] mm per side")
print(f"w_grip window = [{(wm-2*dmax)*1000:.1f}, {(wm-2*dmin)*1000:.2f}] mm  (width 80 mm nominal)")

print("\n=== E14: Wet carton ===")
muw = 0.18
Fw = W/(2*muw)
print(f"F_n,min(wet) = {Fw:.3f} N ; needed indentation = {Fw/k*1000:.2f} mm > 30 mm -> "
      f"{'UNSAFE' if Fw > Fmax else 'OK'}")
print(f"Even static (a=0): {m*g/(2*muw):.2f} N ; max liftable accel at 24 N: "
      f"{2*muw*Fmax/m - g:.3f} m/s^2")
print(f"Min mu needed at 24 N, a=2: {W/(2*Fmax):.3f}")

print("\n=== E15: Wrench transmission at E6 configuration ===")
fext = np.array([0.0, -m*g, 0.0])
dtau = -J.T @ fext
print("f_ext =", fext)
print("Delta tau = -J^T f_ext [N m] =", dtau)
print("Check via lever arms: x_tcp - x_joint_i times m g:")
q1, q2, q3 = q_sol
xs_, ys_ = shoulder(0.55)
p1 = np.array([xs_, ys_])
p2 = p1 + L1*np.array([np.cos(q1), np.sin(q1)])
p3 = p2 + L2*np.array([np.cos(q1+q2), np.sin(q1+q2)])
tcp = fk(0.55, q_sol)[:2]
print("  lever arms:", [tcp[0]-p[0] for p in (p1, p2, p3)])
gq_extra = None
# arm gravity torques at this configuration (point-mass model)
def gq(q):
    q1, q2, q3 = q
    c1, c12, c123 = np.cos(q1), np.cos(q1+q2), np.cos(q1+q2+q3)
    t1 = g*(m1*L1*c1 + m2*(L1*c1+L2*c12) + mg_*(L1*c1+L2*c12+Lg*c123))
    t2 = g*(m2*L2*c12 + mg_*(L2*c12+Lg*c123))
    t3 = g*mg_*Lg*c123
    return np.array([t1, t2, t3])
print("g(q) at this config =", gq(q_sol))
print("tau_hold = g(q) + Delta tau =", gq(q_sol) + dtau)
