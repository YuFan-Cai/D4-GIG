"""Validated continuous Jensen-Shannon divergence of physical GIG/IG priors.

Inputs use(alpha,gamma,lambda); exact IG has(-A,2beta,0). Integration is
over log X with its Jacobian. Node probabilities are calibrated with the
analytic/AMOS normalizer, not renormalized after truncating the support.
"""
import math
import numpy as np
from scipy.special import gammaln
from ._quadrature import _validate, _geometry, _integrate, _edges, _tails
from ._quadrature import log_bessel_k


class JSQuadratureError(FloatingPointError):
    pass


def _log_z(parameters):
    a,g,l=parameters;answer=np.empty_like(a)
    ig=l==0
    answer[ig]=gammaln(-a[ig])+a[ig]*np.log(g[ig]/2.)
    proper=~ig
    answer[proper]=(math.log(2.)+.5*a[proper]*(np.log(g[proper])-np.log(l[proper]))
        +log_bessel_k(a[proper],np.sqrt(g[proper]*l[proper])))
    if not np.isfinite(answer).all():raise JSQuadratureError('Nonfinite independent log normalizer')
    return answer


def _calibrate(geometries,integral,exact_log_z):
    _,mass,log_integrals,_=integral
    log_z=np.stack([g['alpha']*g['mode']-.5*(g['left']+g['right']) for g in geometries])+log_integrals
    multiplier=np.exp(log_z-exact_log_z)
    if not np.isfinite(multiplier).all():raise JSQuadratureError('Absolute prior mass calibration overflowed')
    # Undo the quadrature routine's internal probability normalization.
    # These now approximate p(logX)*dlogX using the independent exact Z.
    return [mass[i]*multiplier[i] for i in (0,1)],multiplier


def _js_from_masses(mass):
    p,q=mass;total=p+q
    d=np.zeros_like(total);np.divide(p-q,total,out=d,where=total>0)
    if (np.abs(d)>1.+1e-12).any():raise JSQuadratureError('Invalid density responsibility')
    d=np.clip(d,-1.,1.)
    # Convex, pointwise nonnegative JS integrand m*phi((p-q)/(p+q)).
    # Series avoids cancellation for nearly equal densities.
    with np.errstate(divide='ignore',invalid='ignore'):
        term1=np.where(1.+d>0,(1.+d)*np.log1p(d),0.)
        term2=np.where(1.-d>0,(1.-d)*np.log1p(-d),0.)
        phi=.5*(term1+term2)
    square=d*d
    phi=np.where(np.abs(d)<1e-3,square*(.5+square*(1./12.+square*(1./30.+square/56.))),phi)
    if not np.isfinite(phi).all() or (phi < -1e-14).any():raise JSQuadratureError('Invalid JS integrand')
    value=(.5*total*np.maximum(phi,0.)).sum(axis=0)
    if not np.isfinite(value).all():raise JSQuadratureError('Nonfinite JS integral')
    return value


def _chunk(p,q,points,max_points,tail_tolerance,quadrature_tolerance,mass_tolerance):
    geometries=[_geometry(p),_geometry(q)]
    exact=np.stack([_log_z(p),_log_z(q)])
    curvature=np.stack([g['curvature'] for g in geometries]);modes=np.stack([g['mode'] for g in geometries])
    initial=np.maximum(np.minimum(8./np.sqrt(curvature),12.),64*np.finfo(float).eps*(1+np.abs(modes)))
    left,right=initial.copy(),initial.copy();log_tolerance=math.log(tail_tolerance)
    for expansion in range(25):
        edges,relative=_edges(geometries,left,right)
        coarse=_integrate(geometries,edges,relative,points,max_points)
        lt,rt=_tails(geometries,edges,relative,coarse[2])
        bad_l=np.max(lt,axis=0)>log_tolerance;bad_r=np.max(rt,axis=0)>log_tolerance
        if np.any(bad_l|bad_r):
            left[:,bad_l]*=1.6;right[:,bad_r]*=1.6;continue
        coarse_mass,coarse_abs_mass=_calibrate(geometries,coarse,exact)
        previous_js=_js_from_masses(coarse_mass);budget=points
        while True:
            budget=min(max(2*budget,coarse[3]+edges.shape[0]-1),max_points)
            fine=_integrate(geometries,edges,relative,budget,max_points)
            if fine[3]<=coarse[3]:raise JSQuadratureError('No distinct refinement grid fits the node cap')
            mass,absolute_mass=_calibrate(geometries,fine,exact)
            value=_js_from_masses(mass)
            js_error=float(np.max(np.abs(value-previous_js)))
            norm_error=float(np.max(np.abs(np.expm1(fine[2]-coarse[2]))))
            absolute_error=float(np.max(np.abs(absolute_mass-1.)))
            if max(js_error,norm_error)<=quadrature_tolerance and absolute_error<=mass_tolerance:break
            if budget>=max_points:
                raise JSQuadratureError('Refinement failed: JSdiff%.3g, normalizerdiff%.3g, absoluteMassError%.3g, nodes%d'%
                    (js_error,norm_error,absolute_error,fine[3]))
            coarse,previous_js,coarse_abs_mass=fine,value,absolute_mass
        lt,rt=_tails(geometries,edges,relative,fine[2])
        bad_l=np.max(lt,axis=0)>log_tolerance;bad_r=np.max(rt,axis=0)>log_tolerance
        if np.any(bad_l|bad_r):
            left[:,bad_l]*=1.6;right[:,bad_r]*=1.6;continue
        tails=(np.exp(lt)+np.exp(rt))*absolute_mass
        js_tail_bound=math.log(2.)*.5*tails.sum(axis=0)
        if (value < -1e-12).any() or (value>math.log(2.)+mass_tolerance).any():
            raise JSQuadratureError('JS violates [0,ln2] beyond numerical tolerance')
        clips=int(((value<0)|(value>math.log(2.))).sum())
        info=dict(points_used=int(fine[3]),tail_expansions=expansion,
            absolute_mass_error=absolute_error,absolute_mass_min=float(absolute_mass.min()),absolute_mass_max=float(absolute_mass.max()),
            JS_refinement_error=js_error,normalizer_refinement_relative_error=norm_error,
            omitted_mixture_mass_bound=float((.5*tails.sum(0)).max()),omitted_JS_tail_bound=float(js_tail_bound.max()),
            tail_bound_relative=float(np.exp(np.maximum(lt,rt)).max()),roundoff_bound_clips=clips)
        return np.clip(value,0.,math.log(2.)),info
    raise JSQuadratureError('Tail bound failed after24 expansions')


def gig_js(p,q,points=64,max_points=2048,tail_tolerance=1e-10,quadrature_tolerance=2e-7,mass_tolerance=1e-6,chunk_size=8):
    """Return per-coordinate continuous JS(P,Q) in nats and diagnostics.

    JS=.5 KL(P||M)+.5 KL(Q||M), M=.5(P+Q). It is not symmetric KL.
    This CPU evaluation function is independent of training losses/gradients.
    """
    p,q=_validate(p,'p'),_validate(q,'q')
    if p.shape!=q.shape:raise ValueError('p,q must have matching[3,N] shapes')
    if points<16 or max_points<2*points or chunk_size<1:raise ValueError('Invalid node/chunk budget')
    info=dict(status='validated',definition='0.5 KL(P||M)+0.5 KL(Q||M); M=0.5(P+Q)',log_base='natural',
        theoretical_interval=[0.,math.log(2.)],comparison='same-coordinate physical X prior distributions',
        integration_variable='log X with Jacobian',support='complete positive real axis, tails bounded numerically',
        normalization='independent IG analytic / GIG AMOS log-normalizer; no truncated-support renormalization',
        truncated_renormalization=False,pixel_count=p.shape[1],points_requested=points,max_points=max_points,
        tail_tolerance=tail_tolerance,quadrature_tolerance=quadrature_tolerance,mass_tolerance=mass_tolerance,
        points_used_max=0,tail_expansions_max=0,absolute_mass_error_max=0.,JS_refinement_error_max=0.,
        normalizer_refinement_relative_error_max=0.,omitted_mixture_mass_bound_max=0.,omitted_JS_tail_bound_max=0.,
        tail_bound_relative_max=0.,roundoff_bound_clips=0)
    values=[]
    for start in range(0,p.shape[1],chunk_size):
        result,diag=_chunk(p[:,start:start+chunk_size],q[:,start:start+chunk_size],points,max_points,
            tail_tolerance,quadrature_tolerance,mass_tolerance)
        values.append(result)
        for dst,src in [('points_used_max','points_used'),('tail_expansions_max','tail_expansions'),
            ('absolute_mass_error_max','absolute_mass_error'),('JS_refinement_error_max','JS_refinement_error'),
            ('normalizer_refinement_relative_error_max','normalizer_refinement_relative_error'),
            ('omitted_mixture_mass_bound_max','omitted_mixture_mass_bound'),('omitted_JS_tail_bound_max','omitted_JS_tail_bound'),
            ('tail_bound_relative_max','tail_bound_relative')]:info[dst]=max(info[dst],diag[src])
        info['roundoff_bound_clips']+=diag['roundoff_bound_clips']
    values=np.concatenate(values);info.update(JS_mean=float(values.mean()),JS_min=float(values.min()),JS_max=float(values.max()))
    return values,info


__all__=['gig_js','JSQuadratureError']
