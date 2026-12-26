//! cuda-oxide's attributes on the CPU: `#[kernel]` and `#[device]` leave a
//! function as it is but for the `#[unroll]` on its loops, `#[cuda_module]`
//! gives each kernel of a module the method that launches it.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::visit_mut::{VisitMut, visit_expr_for_loop_mut, visit_expr_while_mut};
use syn::{
    Attribute, ExprForLoop, ExprWhile, FnArg, GenericArgument, Item, ItemFn, ItemMod, Pat,
    PathArguments, Type, parse_macro_input,
};

/// A device function: an ordinary function here.
#[proc_macro_attribute]
pub fn device(_: TokenStream, item: TokenStream) -> TokenStream {
    without_unroll(parse_macro_input!(item as ItemFn))
}

/// A kernel: an ordinary function here, launched by the method
/// [`macro@cuda_module`] makes for it.
#[proc_macro_attribute]
pub fn kernel(_: TokenStream, item: TokenStream) -> TokenStream {
    without_unroll(parse_macro_input!(item as ItemFn))
}

/// `f` without the `#[unroll]`s, which the device's compiler reads.
fn without_unroll(mut f: ItemFn) -> TokenStream {
    struct Loops;
    fn strip(attributes: &mut Vec<Attribute>) {
        attributes.retain(|a| !is_named(a.path(), "unroll"));
    }
    impl VisitMut for Loops {
        fn visit_expr_for_loop_mut(&mut self, node: &mut ExprForLoop) {
            strip(&mut node.attrs);
            visit_expr_for_loop_mut(self, node);
        }
        fn visit_expr_while_mut(&mut self, node: &mut ExprWhile) {
            strip(&mut node.attrs);
            visit_expr_while_mut(self, node);
        }
    }
    Loops.visit_item_fn_mut(&mut f);
    quote!(#f).into()
}

/// The module with a `LoadedModule`, whose methods launch its kernels, and
/// `load`: cuda-oxide's host interface. A method takes the stream, the
/// launch's shape and the kernel's parameters, a `&DeviceBuffer<T>` for a
/// `&[T]` and a `&mut DeviceBuffer<T>` for a `DisjointSlice<T>`.
#[proc_macro_attribute]
pub fn cuda_module(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut module = parse_macro_input!(item as ItemMod);
    let Some((_, items)) = &mut module.content else {
        return syn::Error::new_spanned(&module, "a module with a body")
            .to_compile_error()
            .into();
    };
    let methods: Vec<_> = items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.attrs.iter().any(|a| is_named(a.path(), "kernel")) => Some(launch(f)),
            _ => None,
        })
        .collect();
    items.push(syn::parse_quote! {
        /// The module's kernels, launched on the CPU
        pub struct LoadedModule {
            context: ::std::sync::Arc<::cuda_core::CudaContext>,
        }
    });
    items.push(syn::parse_quote! {
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        impl LoadedModule { #(#methods)* }
    });
    items.push(syn::parse_quote! {
        pub fn load(
            context: &::std::sync::Arc<::cuda_core::CudaContext>,
        ) -> ::std::result::Result<LoadedModule, ::cuda_core::DriverError> {
            Ok(LoadedModule { context: context.clone() })
        }
    });
    quote!(#module).into()
}

fn is_named(path: &syn::Path, name: &str) -> bool {
    path.segments.last().is_some_and(|s| s.ident == name)
}

/// The method that launches the kernel `f`.
fn launch(f: &ItemFn) -> proc_macro2::TokenStream {
    let name = &f.sig.ident;
    let label = name.to_string();
    let (mut parameters, mut host, mut arguments) = (vec![], vec![], vec![]);
    for (i, input) in f.sig.inputs.iter().enumerate() {
        let FnArg::Typed(input) = input else {
            return syn::Error::new_spanned(input, "a kernel has no self").to_compile_error();
        };
        let id = match &*input.pat {
            Pat::Ident(p) => p.ident.clone(),
            _ => format_ident!("argument_{i}"),
        };
        let ty = &*input.ty;
        if let Some(element) = slice_of(ty) {
            parameters.push(quote!(#id: &::cuda_core::DeviceBuffer<#element>));
            host.push(quote!(let #id: &[#element] = #id.as_slice();));
            arguments.push(quote!(#id));
        } else if let Some(element) = disjoint_slice_of(ty) {
            parameters.push(quote!(#id: &mut ::cuda_core::DeviceBuffer<#element>));
            host.push(quote! {
                let #id = ::cuda_device::Shared::new(#id.as_mut_slice());
            });
            arguments.push(quote!(#id.disjoint()));
        } else if matches!(ty, Type::Ptr(_)) {
            parameters.push(quote!(#id: #ty));
            host.push(quote!(let #id = ::cuda_device::SharedPointer(#id);));
            arguments.push(quote!(#id.get()));
        } else {
            parameters.push(quote!(#id: #ty));
            arguments.push(quote!(#id));
        }
    }
    quote! {
        /// Launch the kernel on the CPU.
        ///
        /// # Safety
        /// As the kernel's on a device: no two threads write one value.
        pub unsafe fn #name(
            &self,
            stream: &::cuda_core::Stream,
            config: ::cuda_core::LaunchConfig,
            #(#parameters),*
        ) -> ::std::result::Result<(), ::cuda_core::DriverError> {
            let _ = (&self.context, stream);
            #(#host)*
            ::cuda_device::launch::run(
                #label,
                config.grid_dim,
                config.block_dim,
                // SAFETY: the caller's promise. By its path: a parameter may
                // have the kernel's name.
                &|| unsafe { self::#name(#(#arguments),*) },
            );
            Ok(())
        }
    }
}

/// `T` of a `&[T]`.
fn slice_of(ty: &Type) -> Option<&Type> {
    let Type::Reference(r) = ty else { return None };
    let Type::Slice(s) = &*r.elem else {
        return None;
    };
    r.mutability.is_none().then_some(&*s.elem)
}

/// `T` of a `DisjointSlice<T>`.
fn disjoint_slice_of(ty: &Type) -> Option<&Type> {
    let Type::Path(p) = ty else { return None };
    let last = p.path.segments.last()?;
    if last.ident != "DisjointSlice" {
        return None;
    }
    let PathArguments::AngleBracketed(a) = &last.arguments else {
        return None;
    };
    a.args.iter().find_map(|a| match a {
        GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}
