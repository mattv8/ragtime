import { forwardRef } from 'react';
import { X } from 'lucide-react';

export interface AnimatedCreateButtonProps {
  isExpanded: boolean;
  onClick: () => void;
  label: string;
  className?: string;
  id?: string;
  disabled?: boolean;
  /** Accessible label for the close button while expanded (default: 'Close') */
  closeLabel?: string;
  /** Passed as aria-describedby on the create button while collapsed */
  ariaDescribedBy?: string;
}

export const AnimatedCreateButton = forwardRef<HTMLButtonElement, AnimatedCreateButtonProps>(
  function AnimatedCreateButton(
    {
      isExpanded,
      onClick,
      label,
      className = '',
      id,
      disabled = false,
      closeLabel = 'Close',
      ariaDescribedBy,
    },
    ref,
  ) {
    if (isExpanded) {
      return (
        <button
          ref={ref}
          id={id}
          type="button"
          className={`close-btn ${className}`}
          onClick={onClick}
          disabled={disabled}
          aria-label={closeLabel}
        >
          <X size={18} />
        </button>
      );
    }

    return (
      <button
        ref={ref}
        id={id}
        type="button"
        className={`btn ${className}`}
        onClick={onClick}
        disabled={disabled}
        aria-describedby={ariaDescribedBy}
      >
        {label}
      </button>
    );
  },
);
