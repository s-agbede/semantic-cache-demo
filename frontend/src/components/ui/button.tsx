import type { ButtonHTMLAttributes } from 'react'
import { cn } from '../../lib/utils'

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'default' | 'outline' | 'ghost' | 'danger'
}

export function Button({ className, variant = 'default', ...props }: ButtonProps) {
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center rounded-lg border px-3 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50',
        variant === 'default' &&
          'border-[#2457bf] bg-[#2563eb] text-white hover:bg-[#1f55c9] shadow-[0_8px_18px_rgba(37,99,235,0.2)]',
        variant === 'outline' && 'border-border bg-transparent text-text hover:border-[#b5c7eb] hover:bg-[#eef4ff]',
        variant === 'ghost' && 'border-transparent bg-transparent text-muted hover:bg-[#eef4ff] hover:text-text',
        variant === 'danger' && 'border-[#ef4444]/40 bg-[#fef2f2] text-[#b91c1c] hover:bg-[#fee2e2]',
        className,
      )}
      {...props}
    />
  )
}
